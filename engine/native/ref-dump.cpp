// Reference outputs from native llama.cpp (CPU), the same llama.cpp the extension runs, for engine
// tests. Built by scripts/build-native-ref.sh, run in Docker (see engine/SPEC.md "Native reference").
//
//   ref-dump MODEL tok    IN OUT            each line of IN -> {"ids":[...]}  (no BOS, special tokens parsed)
//   ref-dump MODEL gen    IN OUT STEPS      each line is a prompt -> {"ids":[prompt incl. BOS],
//                                           "gen":[{"id":t,"top":[[id,logit],...8]}...]}, greedy
//   ref-dump MODEL acts   IN OUTDIR REGEX   first line of IN is a prompt; every f32 contiguous graph
//                                           tensor whose name matches REGEX -> OUTDIR/<name>.f32,
//                                           shapes in OUTDIR/index.json
//   ref-dump MODEL pieces OUT               {"pieces":[[bytes...],...]} for every token id (special=true)
//
// Lines of IN are escaped: "\n" for newline, "\\" for backslash, "\t" for tab.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

static std::string unescape(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[++i];
            o += c == 'n' ? '\n' : c == 't' ? '\t' : c;
        } else {
            o += s[i];
        }
    }
    return o;
}

static std::vector<std::string> read_lines(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::string> lines;
    for (std::string l; std::getline(f, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        lines.push_back(unescape(l));
    }
    return lines;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_bos) {
    std::vector<llama_token> ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), add_bos, true);
    if (n < 0) {
        ids.resize(-n);
        n = llama_tokenize(vocab, text.data(), (int) text.size(), ids.data(), (int) ids.size(), add_bos, true);
    }
    ids.resize(n);
    return ids;
}

static void put_ids(FILE * f, const std::vector<llama_token> & ids) {
    fputc('[', f);
    for (size_t i = 0; i < ids.size(); i++) fprintf(f, i ? ",%d" : "%d", ids[i]);
    fputc(']', f);
}

struct acts_state {
    std::regex                    re;
    std::string                   dir;
    std::map<std::string, std::vector<int64_t>> shapes;
};

static bool acts_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = (acts_state *) ud;
    bool want = t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && std::regex_match(t->name, st->re);
    if (ask) return want;
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        FILE * f = fopen((st->dir + "/" + t->name + ".f32").c_str(), "wb");
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fclose(f);
        st->shapes[t->name] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: ref-dump MODEL tok|gen|acts|pieces ...\n");
        return 1;
    }
    const std::string mode = argv[2];
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers       = 0;
    llama_model * model   = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (mode == "tok") {
        FILE * out = fopen(argv[4], "wb");
        for (auto & line : read_lines(argv[3])) {
            fputs("{\"ids\":", out);
            put_ids(out, tokenize(vocab, line, false));
            fputs("}\n", out);
        }
        fclose(out);
    } else if (mode == "pieces") {
        FILE * out = fopen(argv[3], "wb");
        fputs("{\"pieces\":[", out);
        for (int id = 0; id < llama_vocab_n_tokens(vocab); id++) {
            char buf[256];
            int  n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            fputs(id ? ",[" : "[", out);
            for (int i = 0; i < n; i++) fprintf(out, i ? ",%d" : "%d", (unsigned char) buf[i]);
            fputc(']', out);
        }
        fputs("]}\n", out);
        fclose(out);
    } else if (mode == "gen" || mode == "acts") {
        acts_state         st;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                = 8192;
        cp.n_batch              = 4096;
        cp.n_ubatch             = 4096;
        cp.n_threads = cp.n_threads_batch = 8;
        cp.swa_full                       = true;
        if (mode == "acts") {
            st.re               = std::regex(argv[5]);
            st.dir              = argv[4];
            cp.cb_eval          = acts_cb;
            cp.cb_eval_user_data = &st;
        }
        const int steps = mode == "gen" ? atoi(argv[5]) : 0;
        FILE *    out   = mode == "gen" ? fopen(argv[4], "wb") : nullptr;
        auto      lines = read_lines(argv[3]);
        if (mode == "acts") lines.resize(1);
        for (auto & line : lines) {
            llama_context * ctx = llama_init_from_model(model, cp);  // fresh KV cache per prompt
            auto ids = tokenize(vocab, line, true);
            llama_batch batch = llama_batch_get_one(ids.data(), (int) ids.size());
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "decode failed\n");
                return 1;
            }
            if (out) {
                fputs("{\"ids\":", out);
                put_ids(out, ids);
                fputs(",\"gen\":[", out);
                const int nv = llama_vocab_n_tokens(vocab);
                for (int s = 0; s < steps; s++) {
                    const float * lg = llama_get_logits_ith(ctx, -1);
                    std::vector<int> order(nv);
                    for (int i = 0; i < nv; i++) order[i] = i;
                    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                    llama_token t = order[0];
                    fprintf(out, "%s{\"id\":%d,\"top\":[", s ? "," : "", t);
                    for (int k = 0; k < 8; k++) fprintf(out, "%s[%d,%.6f]", k ? "," : "", order[k], lg[order[k]]);
                    fputs("]}", out);
                    if (llama_vocab_is_eog(vocab, t)) break;
                    batch = llama_batch_get_one(&t, 1);
                    if (llama_decode(ctx, batch)) break;
                }
                fputs("]}\n", out);
            }
            llama_free(ctx);
        }
        if (out) fclose(out);
        if (mode == "acts") {
            FILE * idx = fopen((st.dir + "/index.json").c_str(), "wb");
            fputc('{', idx);
            bool first = true;
            for (auto & [name, ne] : st.shapes) {
                fprintf(idx, "%s\"%s\":[%lld,%lld,%lld,%lld]", first ? "" : ",", name.c_str(), (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) ne[3]);
                first = false;
            }
            fputs("}\n", idx);
            fclose(idx);
        }
    }
    llama_model_free(model);
    return 0;
}
