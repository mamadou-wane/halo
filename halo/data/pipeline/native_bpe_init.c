/* Native C11 BPE model loader, JSON parser, hash tables, and pthread parallel-for helper. */
#include "native_bpe_internal.h"

typedef struct { WorkerFn fn; void *ctx; int32_t tid; } ThreadArg;

static void *pthread_trampoline(void *p) {
    ThreadArg *a = (ThreadArg *)p;
    a->fn(a->tid, a->ctx);
    return NULL;
}

void run_parallel(int32_t nthreads, WorkerFn fn, void *ctx) {
    if (nthreads <= 1) {
        fn(0, ctx);
        return;
    }
    pthread_t *ths = (pthread_t *)malloc((size_t)(nthreads - 1) * sizeof(pthread_t));
    ThreadArg *args = (ThreadArg *)malloc((size_t)(nthreads - 1) * sizeof(ThreadArg));
    for (int32_t t = 1; t < nthreads; ++t) {
        args[t - 1].fn = fn;
        args[t - 1].ctx = ctx;
        args[t - 1].tid = t;
        pthread_create(&ths[t - 1], NULL, pthread_trampoline, &args[t - 1]);
    }
    fn(0, ctx);
    for (int32_t t = 1; t < nthreads; ++t) pthread_join(ths[t - 1], NULL);
    free(ths);
    free(args);
}

/* GPT-2 ByteLevel inverse table: Unicode code point (0..511) -> raw byte (0..255), or -1. */
static int16_t g_bl_inv[512];
static pthread_once_t g_bl_once = PTHREAD_ONCE_INIT;

static void init_byte_level_inv(void) {
    for (int i = 0; i < 512; ++i) g_bl_inv[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            g_bl_inv[b] = (int16_t)b;
        } else {
            g_bl_inv[256 + n] = (int16_t)b;
            ++n;
        }
    }
}

static bool decode_byte_level(const uint8_t *utf8, size_t len, U8Buf *out) {
    out->len = 0;
    u8_reserve(out, len);
    size_t i = 0;
    while (i < len) {
        uint32_t cp = 0;
        i += decode_utf8(utf8 + i, len - i, &cp);
        if (cp >= 512 || g_bl_inv[cp] < 0) return false;
        out->data[out->len++] = (uint8_t)g_bl_inv[cp];
    }
    return true;
}

static void vocab_init(VocabMap *v, size_t initial_cap, size_t arena_reserve) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    v->slots = (VocabSlot *)calloc(cap, sizeof(VocabSlot));
    v->cap = cap;
    v->mask = cap - 1;
    v->count = 0;
    memset(&v->arena, 0, sizeof(v->arena));
    u8_reserve(&v->arena, arena_reserve);
}

static void vocab_free(VocabMap *v) {
    free(v->slots);
    u8_free(&v->arena);
    memset(v, 0, sizeof(*v));
}

static void vocab_rehash(VocabMap *v) {
    size_t ncap = v->cap * 2;
    size_t nmask = ncap - 1;
    VocabSlot *ns = (VocabSlot *)calloc(ncap, sizeof(VocabSlot));
    for (size_t i = 0; i < v->cap; ++i) {
        if (v->slots[i].hash32 == 0) continue;
        uint64_t h = hash_bytes(v->arena.data + v->slots[i].offset, v->slots[i].len_flags & LEN_MASK);
        size_t pos = h & nmask;
        while (ns[pos].hash32 != 0) pos = (pos + 1) & nmask;
        ns[pos] = v->slots[i];
    }
    free(v->slots);
    v->slots = ns;
    v->cap = ncap;
    v->mask = nmask;
}

static void vocab_insert(VocabMap *v, const uint8_t *data, uint32_t len, int32_t id) {
    if ((v->count + 1) * 3 >= v->cap) vocab_rehash(v);
    uint64_t h = hash_bytes(data, len);
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t && (v->slots[pos].len_flags & LEN_MASK) == len &&
            bytes_eq(v->arena.data + v->slots[pos].offset, data, len)) {
            v->slots[pos].id = id;
            return;
        }
        pos = (pos + 1) & v->mask;
    }
    uint32_t off = (uint32_t)v->arena.len;
    u8_append(&v->arena, data, len);
    v->slots[pos].hash32 = t;
    v->slots[pos].offset = off;
    v->slots[pos].len_flags = len;
    v->slots[pos].id = id;
    ++v->count;
}

static void merges_init(MergeMap *m, size_t initial_cap) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    m->slots = (MergeSlot *)malloc(cap * sizeof(MergeSlot));
    for (size_t i = 0; i < cap; ++i) {
        m->slots[i].key = UINT64_MAX;
        m->slots[i].rank = UINT32_MAX;
        m->slots[i].merged_id = -1;
    }
    m->cap = cap;
    m->mask = cap - 1;
    m->count = 0;
}

static void merges_free(MergeMap *m) {
    free(m->slots);
    memset(m, 0, sizeof(*m));
}

static void merges_rehash(MergeMap *m) {
    size_t ncap = m->cap * 2;
    size_t nmask = ncap - 1;
    MergeSlot *ns = (MergeSlot *)malloc(ncap * sizeof(MergeSlot));
    for (size_t i = 0; i < ncap; ++i) {
        ns[i].key = UINT64_MAX;
        ns[i].rank = UINT32_MAX;
        ns[i].merged_id = -1;
    }
    for (size_t i = 0; i < m->cap; ++i) {
        if (m->slots[i].key == UINT64_MAX) continue;
        size_t pos = hash_u64(m->slots[i].key) & nmask;
        while (ns[pos].key != UINT64_MAX) pos = (pos + 1) & nmask;
        ns[pos] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = ncap;
    m->mask = nmask;
}

static void merges_insert(MergeMap *m, int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    if ((m->count + 1) * 2 >= m->cap) merges_rehash(m);
    uint64_t key = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    size_t pos = hash_u64(key) & m->mask;
    while (m->slots[pos].key != UINT64_MAX) {
        if (m->slots[pos].key == key) {
            if (rank < m->slots[pos].rank) {
                m->slots[pos].rank = rank;
                m->slots[pos].merged_id = merged_id;
            }
            return;
        }
        pos = (pos + 1) & m->mask;
    }
    m->slots[pos].key = key;
    m->slots[pos].rank = rank;
    m->slots[pos].merged_id = merged_id;
    ++m->count;
}

/* Minimal RFC-8259 JSON cursor. */
typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} JsonCursor;

static inline void jc_skip_ws(JsonCursor *c) {
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ++c->pos;
        else break;
    }
}

static inline int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static inline void append_utf8(U8Buf *out, uint32_t cp) {
    if (cp < 0x80) {
        u8_push(out, (uint8_t)cp);
    } else if (cp < 0x800) {
        u8_push(out, (uint8_t)(0xC0 | (cp >> 6)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        u8_push(out, (uint8_t)(0xE0 | (cp >> 12)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    } else {
        u8_push(out, (uint8_t)(0xF0 | (cp >> 18)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 12) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    }
}

static bool jc_parse_string(JsonCursor *c, U8Buf *out) {
    jc_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return false;
    ++c->pos;
    out->len = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos++];
        if (ch == '"') return true;
        if (ch != '\\') {
            u8_push(out, (uint8_t)ch);
            continue;
        }
        if (c->pos >= c->len) return false;
        char e = c->s[c->pos++];
        switch (e) {
            case '"': u8_push(out, '"'); break;
            case '\\': u8_push(out, '\\'); break;
            case '/': u8_push(out, '/'); break;
            case 'b': u8_push(out, '\b'); break;
            case 'f': u8_push(out, '\f'); break;
            case 'n': u8_push(out, '\n'); break;
            case 'r': u8_push(out, '\r'); break;
            case 't': u8_push(out, '\t'); break;
            case 'u': {
                if (c->pos + 4 > c->len) return false;
                int h0 = hex_val(c->s[c->pos]), h1 = hex_val(c->s[c->pos + 1]),
                    h2 = hex_val(c->s[c->pos + 2]), h3 = hex_val(c->s[c->pos + 3]);
                if ((h0 | h1 | h2 | h3) < 0) return false;
                uint32_t u = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                c->pos += 4;
                if (u >= 0xD800 && u <= 0xDBFF && c->pos + 6 <= c->len &&
                    c->s[c->pos] == '\\' && c->s[c->pos + 1] == 'u') {
                    int l0 = hex_val(c->s[c->pos + 2]), l1 = hex_val(c->s[c->pos + 3]),
                        l2 = hex_val(c->s[c->pos + 4]), l3 = hex_val(c->s[c->pos + 5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            u = 0x10000u + (((u - 0xD800u) << 10) | (low - 0xDC00u));
                            c->pos += 6;
                        }
                    }
                }
                append_utf8(out, u);
                break;
            }
            default: return false;
        }
    }
    return false;
}

static bool jc_parse_int(JsonCursor *c, int64_t *val) {
    jc_skip_ws(c);
    if (c->pos >= c->len) return false;
    bool neg = false;
    if (c->s[c->pos] == '-') { neg = true; ++c->pos; }
    if (c->pos >= c->len || c->s[c->pos] < '0' || c->s[c->pos] > '9') return false;
    int64_t v = 0;
    while (c->pos < c->len && c->s[c->pos] >= '0' && c->s[c->pos] <= '9') {
        v = v * 10 + (c->s[c->pos++] - '0');
    }
    *val = neg ? -v : v;
    return true;
}

static bool jc_parse_bool(JsonCursor *c, bool *val) {
    jc_skip_ws(c);
    if (c->pos + 4 <= c->len && memcmp(c->s + c->pos, "true", 4) == 0) {
        c->pos += 4;
        *val = true;
        return true;
    }
    if (c->pos + 5 <= c->len && memcmp(c->s + c->pos, "false", 5) == 0) {
        c->pos += 5;
        *val = false;
        return true;
    }
    return false;
}

static bool jc_is_null(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->pos + 4 <= c->len && memcmp(c->s + c->pos, "null", 4) == 0) {
        c->pos += 4;
        return true;
    }
    return false;
}

static bool jc_skip_value(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->pos >= c->len) return false;
    char ch = c->s[c->pos];
    if (ch == '"') {
        ++c->pos;
        while (c->pos < c->len) {
            char sc = c->s[c->pos++];
            if (sc == '\\') {
                if (c->pos >= c->len) return false;
                ++c->pos;
            } else if (sc == '"') {
                return true;
            }
        }
        return false;
    }
    if (ch == '{' || ch == '[') {
        int depth = 1;
        ++c->pos;
        while (c->pos < c->len && depth > 0) {
            char sc = c->s[c->pos++];
            if (sc == '"') {
                while (c->pos < c->len) {
                    char q = c->s[c->pos++];
                    if (q == '\\') {
                        if (c->pos >= c->len) return false;
                        ++c->pos;
                    } else if (q == '"') {
                        break;
                    }
                }
            } else if (sc == '{' || sc == '[') {
                ++depth;
            } else if (sc == '}' || sc == ']') {
                --depth;
            }
        }
        return depth == 0;
    }
    while (c->pos < c->len) {
        char sc = c->s[c->pos];
        if (sc == ',' || sc == '}' || sc == ']' || sc == ' ' || sc == '\t' || sc == '\n' || sc == '\r') break;
        ++c->pos;
    }
    return true;
}

static inline bool buf_eq_lit(const U8Buf *b, const char *lit) {
    size_t n = strlen(lit);
    return b->len == n && (n == 0 || memcmp(b->data, lit, n) == 0);
}

static uint64_t fnv1a_added(int64_t id, const uint8_t *s, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)id;
    h *= 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int64_t bpe_model_vocab_count(void *handle) { return ((const BpeModel *)handle)->raw_vocab_count; }
int64_t bpe_model_added_count(void *handle) { return ((const BpeModel *)handle)->raw_added_count; }
uint64_t bpe_model_added_fingerprint(void *handle) { return ((const BpeModel *)handle)->added_fingerprint; }

void bpe_destroy(void *handle) {
    if (!handle) return;
    BpeModel *m = (BpeModel *)handle;
    vocab_free(&m->vocab);
    merges_free(&m->merges);
    free(m->uclass);
    u8_free(&m->added_arena);
    free(m->added_lits);
    free(m);
}

/* Parse tokenizer.json directly; verifies model BPE fields and added_tokens flags inline without Python json.loads. */
void *bpe_create(
    const char *json_str,
    size_t json_len,
    const uint8_t *uclass_table,
    int regex_kind,
    int is_byte_level,
    int needs_nfc,
    int num_threads
) {
    pthread_once(&g_bl_once, init_byte_level_inv);
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    m->uclass = (uint8_t *)malloc(0x110000);
    memcpy(m->uclass, uclass_table, 0x110000);
    m->regex_kind = regex_kind;
    m->is_byte_level = is_byte_level != 0;
    m->needs_nfc = needs_nfc != 0;
    m->single_added_byte = -1;
    m->unk_id = -1;
    for (int i = 0; i < 256; ++i) m->byte_to_id[i] = -1;
    for (int i = 0; i < 128; ++i) m->sp_ascii_to_id[i] = -1;

    JsonCursor cur = {json_str, json_len, 0};
    jc_skip_ws(&cur);
    if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { bpe_destroy(m); return NULL; }

    size_t merges_pos = 0;
    bool has_merges = false, has_vocab = false, is_bpe = false, has_unk_token = false;
    U8Buf key = {0}, val = {0}, tok_a = {0}, tok_b = {0}, dec_a = {0}, dec_b = {0}, merged_b = {0}, unk_str = {0};

    bool ok = true;
    while (ok && cur.pos < cur.len) {
        jc_skip_ws(&cur);
        if (cur.pos >= cur.len || cur.s[cur.pos] == '}') break;
        if (!jc_parse_string(&cur, &key)) { ok = false; break; }
        jc_skip_ws(&cur);
        if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { ok = false; break; }
        jc_skip_ws(&cur);

        if (buf_eq_lit(&key, "added_tokens")) {
            if (cur.pos >= cur.len || cur.s[cur.pos++] != '[') { ok = false; break; }
            while (ok && cur.pos < cur.len) {
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos] == ']') { ++cur.pos; break; }
                if (cur.s[cur.pos++] != '{') { ok = false; break; }
                val.len = 0;
                int64_t added_id = -1;
                while (ok && cur.pos < cur.len) {
                    jc_skip_ws(&cur);
                    if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                    U8Buf ak = {0};
                    if (!jc_parse_string(&cur, &ak)) { u8_free(&ak); ok = false; break; }
                    jc_skip_ws(&cur);
                    if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { u8_free(&ak); ok = false; break; }
                    if (buf_eq_lit(&ak, "id")) {
                        if (!jc_parse_int(&cur, &added_id)) ok = false;
                    } else if (buf_eq_lit(&ak, "content")) {
                        if (!jc_parse_string(&cur, &val)) ok = false;
                    } else if (buf_eq_lit(&ak, "single_word") || buf_eq_lit(&ak, "lstrip") ||
                               buf_eq_lit(&ak, "rstrip") || buf_eq_lit(&ak, "normalized")) {
                        bool flag = false;
                        if (!jc_parse_bool(&cur, &flag) || flag) ok = false;
                    } else {
                        if (!jc_skip_value(&cur)) ok = false;
                    }
                    u8_free(&ak);
                    jc_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
                }
                if (ok) {
                    ++m->raw_added_count;
                    m->added_fingerprint ^= fnv1a_added(added_id, val.data, val.len);
                }
                if (ok && val.len > 0) {
                    uint8_t b0 = val.data[0];
                    m->added_first[b0] = 1;
                    if (val.len == 1) {
                        m->added_1byte[b0] = 1;
                        m->has_added_1byte = true;
                    } else {
                        uint32_t pair = (((uint32_t)b0) << 8) | val.data[1];
                        m->added_2byte[pair >> 3] |= (uint8_t)(1u << (pair & 7));
                    }
                    if (m->added_count >= m->added_cap) {
                        size_t nc = m->added_cap ? m->added_cap * 2 : 64;
                        m->added_lits = (AddedLit *)realloc(m->added_lits, nc * sizeof(AddedLit));
                        m->added_cap = nc;
                    }
                    m->added_lits[m->added_count].offset = (uint32_t)m->added_arena.len;
                    m->added_lits[m->added_count].len = (uint32_t)val.len;
                    ++m->added_count;
                    u8_append(&m->added_arena, val.data, val.len);
                }
                jc_skip_ws(&cur);
                if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
            }
        } else if (buf_eq_lit(&key, "model")) {
            if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { ok = false; break; }
            while (ok && cur.pos < cur.len) {
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                U8Buf mk = {0};
                if (!jc_parse_string(&cur, &mk)) { u8_free(&mk); ok = false; break; }
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { u8_free(&mk); ok = false; break; }
                jc_skip_ws(&cur);
                if (buf_eq_lit(&mk, "type")) {
                    if (!jc_parse_string(&cur, &val) || !buf_eq_lit(&val, "BPE")) ok = false;
                    else is_bpe = true;
                } else if (buf_eq_lit(&mk, "dropout")) {
                    if (!jc_is_null(&cur)) ok = false;
                } else if (buf_eq_lit(&mk, "continuing_subword_prefix") || buf_eq_lit(&mk, "end_of_word_suffix")) {
                    if (!jc_is_null(&cur)) {
                        if (!jc_parse_string(&cur, &val) || val.len != 0) ok = false;
                    }
                } else if (buf_eq_lit(&mk, "unk_token")) {
                    if (!jc_is_null(&cur)) {
                        if (!jc_parse_string(&cur, &unk_str)) ok = false;
                        else has_unk_token = true;
                    }
                } else if (buf_eq_lit(&mk, "ignore_merges")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->ignore_merges)) ok = false;
                } else if (buf_eq_lit(&mk, "byte_fallback")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->byte_fallback)) ok = false;
                } else if (buf_eq_lit(&mk, "fuse_unk")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->fuse_unk)) ok = false;
                } else if (buf_eq_lit(&mk, "vocab")) {
                    if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { ok = false; }
                    else {
                        size_t est = json_len / 48;
                        if (est < 2048) est = 2048;
                        if (est > (1u << 19)) est = 1u << 19;
                        vocab_init(&m->vocab, est, json_len / 5);
                        while (ok && cur.pos < cur.len) {
                            jc_skip_ws(&cur);
                            if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                            if (!jc_parse_string(&cur, &val)) { ok = false; break; }
                            jc_skip_ws(&cur);
                            if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { ok = false; break; }
                            int64_t tid = 0;
                            if (!jc_parse_int(&cur, &tid)) { ok = false; break; }
                            ++m->raw_vocab_count;
                            if (m->is_byte_level) {
                                if (decode_byte_level(val.data, val.len, &dec_a)) {
                                    vocab_insert(&m->vocab, dec_a.data, (uint32_t)dec_a.len, (int32_t)tid);
                                    if (dec_a.len == 1) m->byte_to_id[dec_a.data[0]] = (int32_t)tid;
                                }
                            } else {
                                vocab_insert(&m->vocab, val.data, (uint32_t)val.len, (int32_t)tid);
                                if (val.len == 6 && val.data[0] == '<' && val.data[1] == '0' &&
                                    val.data[2] == 'x' && val.data[5] == '>') {
                                    int hi = hex_val((char)val.data[3]), lo = hex_val((char)val.data[4]);
                                    if (hi >= 0 && lo >= 0) m->byte_to_id[(hi << 4) | lo] = (int32_t)tid;
                                }
                            }
                            jc_skip_ws(&cur);
                            if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
                        }
                        has_vocab = true;
                    }
                } else if (buf_eq_lit(&mk, "merges")) {
                    merges_pos = cur.pos;
                    has_merges = true;
                    if (!jc_skip_value(&cur)) ok = false;
                } else {
                    if (!jc_skip_value(&cur)) ok = false;
                }
                u8_free(&mk);
                jc_skip_ws(&cur);
                if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
            }
        } else {
            if (!jc_skip_value(&cur)) { ok = false; break; }
        }
        jc_skip_ws(&cur);
        if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
    }

    if (!ok || !is_bpe || !has_vocab || !has_merges) goto fail;
    if (m->is_byte_level || m->byte_fallback) {
        for (int b = 0; b < 256; ++b) {
            if (m->byte_to_id[b] < 0) goto fail;
        }
    }
    if (has_unk_token) {
        m->unk_id = vocab_find(&m->vocab, unk_str.data, (uint32_t)unk_str.len, hash_bytes(unk_str.data, unk_str.len));
    }

    {
        int first_count = 0, last_first = -1;
        for (int b = 0; b < 256; ++b) {
            uint8_t f = 0;
            if (m->added_first[b]) { f |= 1; ++first_count; last_first = b; }
            if (m->needs_nfc && b >= 0x80) f |= 2;
            m->scan_flag[b] = f;
        }
        if (first_count == 1 && last_first < 0x80) m->single_added_byte = last_first;
    }

    if (!m->is_byte_level) {
        static const uint8_t SPIECE[3] = {0xE2, 0x96, 0x81};
        for (int b = 0; b < 128; ++b) {
            if (b == ' ') {
                m->sp_ascii_to_id[b] = vocab_find(&m->vocab, SPIECE, 3, hash_bytes(SPIECE, 3));
            } else {
                uint8_t ch = (uint8_t)b;
                m->sp_ascii_to_id[b] = vocab_find(&m->vocab, &ch, 1, hash_bytes(&ch, 1));
            }
            if (b != ' ' && m->sp_ascii_to_id[b] >= 0) m->sp_break_before_space[b] = 1;
        }
    }

    {
        JsonCursor mcur = {json_str, json_len, merges_pos};
        jc_skip_ws(&mcur);
        if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != '[') goto fail;
        size_t est_m = m->vocab.count * 2;
        if (est_m < 2048) est_m = 2048;
        if (est_m > (1u << 20)) est_m = 1u << 20;
        merges_init(&m->merges, est_m);
        uint32_t rank = 0;
        while (mcur.pos < mcur.len) {
            jc_skip_ws(&mcur);
            if (mcur.pos >= mcur.len || mcur.s[mcur.pos] == ']') break;
            if (mcur.s[mcur.pos] == '[') {
                ++mcur.pos;
                if (!jc_parse_string(&mcur, &tok_a)) goto fail;
                jc_skip_ws(&mcur);
                if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ',') goto fail;
                if (!jc_parse_string(&mcur, &tok_b)) goto fail;
                jc_skip_ws(&mcur);
                if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ']') goto fail;
            } else {
                if (!jc_parse_string(&mcur, &val)) goto fail;
                const uint8_t *sp = (const uint8_t *)memchr(val.data, ' ', val.len);
                if (!sp) goto fail;
                size_t sp_idx = (size_t)(sp - val.data);
                tok_a.len = 0;
                tok_b.len = 0;
                u8_append(&tok_a, val.data, sp_idx);
                u8_append(&tok_b, val.data + sp_idx + 1, val.len - sp_idx - 1);
            }
            const U8Buf *pa_buf = &tok_a, *pb_buf = &tok_b;
            bool pair_ok = true;
            if (m->is_byte_level) {
                pair_ok = decode_byte_level(tok_a.data, tok_a.len, &dec_a) &&
                          decode_byte_level(tok_b.data, tok_b.len, &dec_b);
                pa_buf = &dec_a;
                pb_buf = &dec_b;
            }
            if (pair_ok) {
                int32_t ida = vocab_find(&m->vocab, pa_buf->data, (uint32_t)pa_buf->len, hash_bytes(pa_buf->data, pa_buf->len));
                int32_t idb = vocab_find(&m->vocab, pb_buf->data, (uint32_t)pb_buf->len, hash_bytes(pb_buf->data, pb_buf->len));
                if (ida >= 0 && idb >= 0) {
                    merged_b.len = 0;
                    u8_append(&merged_b, pa_buf->data, pa_buf->len);
                    u8_append(&merged_b, pb_buf->data, pb_buf->len);
                    int32_t idm = vocab_find(
                        &m->vocab, merged_b.data, (uint32_t)merged_b.len, hash_bytes(merged_b.data, merged_b.len)
                    );
                    if (idm >= 0) {
                        merges_insert(&m->merges, ida, idb, rank, idm);
                        if (!m->is_byte_level && pa_buf->len > 0 && pb_buf->len >= 3 &&
                            pb_buf->data[0] == 0xE2 && pb_buf->data[1] == 0x96 && pb_buf->data[2] == 0x81) {
                            uint8_t last_b = pa_buf->data[pa_buf->len - 1];
                            if (last_b < 0x80) m->sp_break_before_space[last_b] = 0;
                        }
                    }
                }
            }
            ++rank;
            jc_skip_ws(&mcur);
            if (mcur.pos < mcur.len && mcur.s[mcur.pos] == ',') ++mcur.pos;
        }
    }

    if (m->is_byte_level) {
        if (m->ignore_merges) {
            for (size_t i = 0; i < m->vocab.cap; ++i) {
                if (m->vocab.slots[i].hash32 != 0) m->vocab.slots[i].len_flags |= CANONICAL_BIT;
            }
        } else {
            int32_t nt = num_threads < 1 ? 1 : (num_threads > 16 ? 16 : num_threads);
            bpe_mark_canonical_parallel(m, nt);
        }
    }

    u8_free(&key); u8_free(&val); u8_free(&tok_a); u8_free(&tok_b);
    u8_free(&dec_a); u8_free(&dec_b); u8_free(&merged_b); u8_free(&unk_str);
    return m;

fail:
    u8_free(&key); u8_free(&val); u8_free(&tok_a); u8_free(&tok_b);
    u8_free(&dec_a); u8_free(&dec_b); u8_free(&merged_b); u8_free(&unk_str);
    bpe_destroy(m);
    return NULL;
}
