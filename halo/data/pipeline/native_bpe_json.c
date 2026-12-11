/* Native C11 JSON cursor, ByteLevel decoder, UAX #15 NFC table loader, and pthread parallel-for helper. */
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
    uint8_t *started = (uint8_t *)calloc((size_t)(nthreads - 1), sizeof(uint8_t));
    if (!ths || !args || !started) {
        free(ths);
        free(args);
        free(started);
        for (int32_t t = 0; t < nthreads; ++t) fn(t, ctx);
        return;
    }
    for (int32_t t = 1; t < nthreads; ++t) {
        args[t - 1].fn = fn;
        args[t - 1].ctx = ctx;
        args[t - 1].tid = t;
        if (pthread_create(&ths[t - 1], NULL, pthread_trampoline, &args[t - 1]) == 0) {
            started[t - 1] = 1;
        }
    }
    fn(0, ctx);
    for (int32_t t = 1; t < nthreads; ++t) {
        if (!started[t - 1]) fn(t, ctx);
    }
    for (int32_t t = 1; t < nthreads; ++t) {
        if (started[t - 1]) pthread_join(ths[t - 1], NULL);
    }
    free(ths);
    free(args);
    free(started);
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

void ensure_byte_level_inv(void) { pthread_once(&g_bl_once, init_byte_level_inv); }

bool decode_byte_level(const uint8_t *utf8, size_t len, U8Buf *out) {
    out->len = 0;
    u8_reserve(out, len);
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = utf8[i];
        if (b0 < 0x80) {
            int16_t inv = g_bl_inv[b0];
            if (inv < 0) return false;
            out->data[out->len++] = (uint8_t)inv;
            ++i;
            continue;
        }
        uint32_t cp = 0;
        i += decode_utf8(utf8 + i, len - i, &cp);
        if (cp >= 512 || g_bl_inv[cp] < 0) return false;
        out->data[out->len++] = (uint8_t)g_bl_inv[cp];
    }
    return true;
}

void load_nfc_detail_tables(BpeModel *m, const uint8_t *blob, size_t blob_len) {
    if (!blob || blob_len < 12) return;
    uint32_t hdr[3];
    memcpy(hdr, blob, 12);
    size_t n_ccc = hdr[0], n_no = hdr[1], n_pairs = hdr[2];
    size_t need = 12u + n_ccc * 4u + n_no * 4u + n_pairs * 8u;
    if (need > blob_len) return;

    const uint8_t *p = blob + 12;
    size_t ccc_cap = 256;
    while (ccc_cap < n_ccc * 2 + 1) ccc_cap <<= 1;
    m->nfc_ccc_slots = (uint32_t *)calloc(ccc_cap, sizeof(uint32_t));
    m->nfc_ccc_mask = ccc_cap - 1;
    for (size_t i = 0; i < n_ccc; ++i) {
        uint32_t entry;
        memcpy(&entry, p, 4);
        p += 4;
        uint32_t cp = entry >> 8;
        size_t pos = ((size_t)(cp * 2654435761u)) & m->nfc_ccc_mask;
        while (m->nfc_ccc_slots[pos] != 0) pos = (pos + 1u) & m->nfc_ccc_mask;
        m->nfc_ccc_slots[pos] = entry;
    }

    size_t no_cap = 256;
    while (no_cap < n_no * 2 + 1) no_cap <<= 1;
    m->nfc_no_slots = (uint32_t *)calloc(no_cap, sizeof(uint32_t));
    m->nfc_no_mask = no_cap - 1;
    for (size_t i = 0; i < n_no; ++i) {
        uint32_t cp;
        memcpy(&cp, p, 4);
        p += 4;
        uint32_t entry = cp | 0x80000000u;
        size_t pos = ((size_t)(cp * 2654435761u)) & m->nfc_no_mask;
        while (m->nfc_no_slots[pos] != 0) pos = (pos + 1u) & m->nfc_no_mask;
        m->nfc_no_slots[pos] = entry;
    }

    size_t pair_cap = 256;
    while (pair_cap < n_pairs * 2 + 1) pair_cap <<= 1;
    m->nfc_pair_slots = (uint64_t *)calloc(pair_cap, sizeof(uint64_t));
    m->nfc_pair_mask = pair_cap - 1;
    for (size_t i = 0; i < n_pairs; ++i) {
        uint64_t pair;
        memcpy(&pair, p, 8);
        p += 8;
        uint64_t entry = pair | (1ULL << 63);
        size_t pos = (size_t)(hash_u64(entry) & m->nfc_pair_mask);
        while (m->nfc_pair_slots[pos] != 0) pos = (pos + 1u) & m->nfc_pair_mask;
        m->nfc_pair_slots[pos] = entry;
    }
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

bool jc_parse_string(JsonCursor *c, U8Buf *out) {
    jc_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return false;
    ++c->pos;
    out->len = 0;
    const char *s = c->s;
    size_t len = c->len;
    size_t pos = c->pos;
    while (pos < len) {
        size_t span_start = pos;
        while (pos < len && s[pos] != '"' && s[pos] != '\\') ++pos;
        if (pos > span_start) u8_append(out, (const uint8_t *)(s + span_start), pos - span_start);
        if (pos >= len) { c->pos = pos; return false; }
        if (s[pos] == '"') { c->pos = pos + 1; return true; }
        ++pos;
        if (pos >= len) { c->pos = pos; return false; }
        char e = s[pos++];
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
                if (pos + 4 > len) { c->pos = pos; return false; }
                int h0 = hex_val(s[pos]), h1 = hex_val(s[pos + 1]),
                    h2 = hex_val(s[pos + 2]), h3 = hex_val(s[pos + 3]);
                if ((h0 | h1 | h2 | h3) < 0) { c->pos = pos; return false; }
                uint32_t u = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                pos += 4;
                if (u >= 0xD800 && u <= 0xDBFF && pos + 6 <= len &&
                    s[pos] == '\\' && s[pos + 1] == 'u') {
                    int l0 = hex_val(s[pos + 2]), l1 = hex_val(s[pos + 3]),
                        l2 = hex_val(s[pos + 4]), l3 = hex_val(s[pos + 5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            u = 0x10000u + (((u - 0xD800u) << 10) | (low - 0xDC00u));
                            pos += 6;
                        }
                    }
                }
                append_utf8(out, u);
                break;
            }
            default: c->pos = pos; return false;
        }
    }
    c->pos = pos;
    return false;
}

bool jc_parse_int(JsonCursor *c, int64_t *val) {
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

bool jc_parse_bool(JsonCursor *c, bool *val) {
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

bool jc_is_null(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->pos + 4 <= c->len && memcmp(c->s + c->pos, "null", 4) == 0) {
        c->pos += 4;
        return true;
    }
    return false;
}

bool jc_skip_value(JsonCursor *c) {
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
