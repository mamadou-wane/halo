/* Parallel tokenizer.json BPE merges parser & vocab lookup (-O1). */
#include "native_bpe_internal.h"

typedef struct {
    int32_t ida;
    int32_t idb;
    int32_t idm;
    uint32_t rel_rank;
} ParsedMerge;

typedef struct {
    size_t start;
    size_t end;
    ParsedMerge *items;
    size_t len;
    size_t cap;
    uint32_t raw_count;
    uint8_t sp_clear[128];
    uint64_t sp_adj_bits[129][3];
    bool sp_has_bf_merge;
    int failed;
} MergePart;

static inline void sp_adj_set(uint64_t bits[129][3], int last, int first) {
    bits[last][first >> 6] |= (1ULL << (first & 63));
}

typedef struct {
    const BpeModel *m;
    const char *json_str;
    MergePart *parts;
    int32_t nparts;
} MergeParseCtx;

static void merges_parse_worker(int32_t tid, void *arg) {
    MergeParseCtx *ctx = (MergeParseCtx *)arg;
    if (tid >= ctx->nparts) return;
    const BpeModel *m = ctx->m;
    MergePart *part = &ctx->parts[tid];

    size_t cap = (part->end - part->start) / 36 + 64;
    if (cap < 64) cap = 64;
    part->items = (ParsedMerge *)malloc(cap * sizeof(ParsedMerge));
    part->cap = cap;
    part->len = 0;
    part->raw_count = 0;
    memset(part->sp_clear, 0, sizeof(part->sp_clear));
    memset(part->sp_adj_bits, 0, sizeof(part->sp_adj_bits));
    part->sp_has_bf_merge = false;

    JsonCursor mcur = {ctx->json_str, part->end, part->start};
    U8Buf val = {0}, tok_a = {0}, tok_b = {0}, dec_a = {0}, dec_b = {0}, merged_b = {0};

    while (mcur.pos < mcur.len) {
        jc_skip_ws(&mcur);
        if (mcur.pos >= mcur.len) break;
        if (mcur.s[mcur.pos] == ']') { part->failed = 1; break; }
        if (mcur.s[mcur.pos] == '[') {
            ++mcur.pos;
            if (!jc_parse_string(&mcur, &tok_a)) { part->failed = 1; break; }
            jc_skip_ws(&mcur);
            if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ',') { part->failed = 1; break; }
            if (!jc_parse_string(&mcur, &tok_b)) { part->failed = 1; break; }
            jc_skip_ws(&mcur);
            if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ']') { part->failed = 1; break; }
        } else {
            if (!jc_parse_string(&mcur, &val)) { part->failed = 1; break; }
            const uint8_t *sp = (const uint8_t *)memchr(val.data, ' ', val.len);
            if (!sp) { part->failed = 1; break; }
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
        uint32_t rel_rank = part->raw_count++;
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
                    if (part->len >= part->cap) {
                        part->cap *= 2;
                        part->items = (ParsedMerge *)realloc(part->items, part->cap * sizeof(ParsedMerge));
                    }
                    part->items[part->len++] = (ParsedMerge){ida, idb, idm, rel_rank};
                    if (!m->is_byte_level && pa_buf->len > 0 && pb_buf->len > 0) {
                        if (m->byte_fallback &&
                            ((pa_buf->len == 6 && pa_buf->data[0] == '<' && pa_buf->data[1] == '0' &&
                              pa_buf->data[2] == 'x' && pa_buf->data[5] == '>') ||
                             (pb_buf->len == 6 && pb_buf->data[0] == '<' && pb_buf->data[1] == '0' &&
                              pb_buf->data[2] == 'x' && pb_buf->data[5] == '>'))) {
                            part->sp_has_bf_merge = true;
                        }
                        bool pa_is_sp = (pa_buf->len >= 3 && pa_buf->data[pa_buf->len - 3] == 0xE2 &&
                                         pa_buf->data[pa_buf->len - 2] == 0x96 && pa_buf->data[pa_buf->len - 1] == 0x81);
                        bool pb_is_sp = (pb_buf->len >= 3 && pb_buf->data[0] == 0xE2 &&
                                         pb_buf->data[1] == 0x96 && pb_buf->data[2] == 0x81);
                        int last = pa_is_sp ? (int)' ' : (pa_buf->data[pa_buf->len - 1] < 0x80 ? (int)pa_buf->data[pa_buf->len - 1] : 128);
                        int first = pb_is_sp ? (int)' ' : (pb_buf->data[0] < 0x80 ? (int)pb_buf->data[0] : 128);
                        sp_adj_set(part->sp_adj_bits, last, first);
                        if (pa_is_sp) sp_adj_set(part->sp_adj_bits, 128, first);
                        if (pb_is_sp) {
                            sp_adj_set(part->sp_adj_bits, last, 128);
                            if (pa_is_sp) sp_adj_set(part->sp_adj_bits, 128, 128);
                            uint8_t last_b = pa_buf->data[pa_buf->len - 1];
                            if (last_b < 0x80) part->sp_clear[last_b] = 1;
                        }
                    }
                }
            }
        }
        jc_skip_ws(&mcur);
        if (mcur.pos < mcur.len && mcur.s[mcur.pos] == ',') ++mcur.pos;
    }

    u8_free(&val); u8_free(&tok_a); u8_free(&tok_b);
    u8_free(&dec_a); u8_free(&dec_b); u8_free(&merged_b);
}

static size_t find_merge_line_start(const char *s, size_t from, size_t end, char delim) {
    size_t pos = from;
    while (pos < end) {
        const void *nl = memchr(s + pos, '\n', end - pos);
        if (!nl) return end;
        pos = (size_t)((const char *)nl - s) + 1;
        size_t p = pos;
        while (p < end && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r')) ++p;
        if (p < end && s[p] == delim) return p;
    }
    return end;
}

bool bpe_parse_merges_parallel(
    BpeModel *m, const char *json_str, size_t merges_pos, size_t merges_end, int32_t num_threads
) {
    if (merges_pos >= merges_end) return false;
    JsonCursor cur = {json_str, merges_end, merges_pos};
    jc_skip_ws(&cur);
    if (cur.pos >= cur.len || cur.s[cur.pos++] != '[') return false;
    size_t arr_start = cur.pos;
    size_t arr_end = merges_end;
    while (arr_end > arr_start && json_str[arr_end - 1] != ']') --arr_end;
    if (arr_end <= arr_start) return false;
    --arr_end; /* Exclude closing ']'. */

    size_t first = arr_start;
    while (first < arr_end && (json_str[first] == ' ' || json_str[first] == '\t' ||
                               json_str[first] == '\n' || json_str[first] == '\r')) {
        ++first;
    }

    if (first >= arr_end) {
        merges_init(&m->merges, 2048);
        return true;
    }

    char entry_char = json_str[first];
    if (entry_char != '[' && entry_char != '"') return false;

    int32_t nt = num_threads < 1 ? 1 : (num_threads > 16 ? 16 : num_threads);
    size_t span = arr_end - first;
    MergePart *parts = (MergePart *)calloc(16, sizeof(MergePart));
    if (!parts) return false;
    int32_t nparts = 0;

    if (nt <= 1 || span < 65536) {
        parts[0].start = first;
        parts[0].end = arr_end;
        nparts = 1;
    } else {
        size_t prev = first;
        for (int32_t k = 1; k < nt; ++k) {
            size_t target = first + (span * (size_t)k) / (size_t)nt;
            if (target <= prev) continue;
            size_t cut = find_merge_line_start(json_str, target, arr_end, entry_char);
            if (cut > prev && cut < arr_end) {
                parts[nparts].start = prev;
                parts[nparts].end = cut;
                ++nparts;
                prev = cut;
            }
        }
        parts[nparts].start = prev;
        parts[nparts].end = arr_end;
        ++nparts;
    }

    MergeParseCtx mctx = {m, json_str, parts, nparts};
    run_parallel(nparts, merges_parse_worker, &mctx);

    bool ok = true;
    size_t total_merges = 0;
    for (int32_t p = 0; p < nparts; ++p) {
        if (parts[p].failed) ok = false;
        total_merges += parts[p].len;
    }
    if (ok) {
        /* Exact capacity avoids a 16 MB merges_rehash on large vocabs (e.g. Gemma 4: 514,906 merges). */
        size_t exact_cap = (total_merges * 5) / 3 + 32;
        if (exact_cap < 2048) exact_cap = 2048;
        merges_init(&m->merges, exact_cap);
        uint32_t rank_base = 0;
        uint64_t merged_adj[129][3];
        memset(merged_adj, 0, sizeof(merged_adj));
        for (int32_t p = 0; p < nparts; ++p) {
            const MergePart *part = &parts[p];
            for (size_t i = 0; i < part->len; ++i) {
                const ParsedMerge *it = &part->items[i];
                merges_insert(&m->merges, it->ida, it->idb, rank_base + it->rel_rank, it->idm);
            }
            if (!m->is_byte_level) {
                if (part->sp_has_bf_merge) m->sp_has_bf_merge = true;
                for (int c = 0; c < 128; ++c) {
                    if (part->sp_clear[c]) m->sp_break_before_space[c] = 0;
                }
                for (int r = 0; r < 129; ++r) {
                    merged_adj[r][0] |= part->sp_adj_bits[r][0];
                    merged_adj[r][1] |= part->sp_adj_bits[r][1];
                    merged_adj[r][2] |= part->sp_adj_bits[r][2];
                }
            }
            rank_base += part->raw_count;
        }
        if (!m->is_byte_level) {
            for (int r = 0; r < 129; ++r) {
                for (int c = 0; c < 129; ++c) {
                    m->sp_can_merge[r][c] = (uint8_t)((merged_adj[r][c >> 6] >> (c & 63)) & 1ULL);
                }
            }
        }
    }

    for (int32_t p = 0; p < nparts; ++p) free(parts[p].items);
    free(parts);
    return ok;
}

void bpe_init_sp_tables(BpeModel *m) {
    if (m->is_byte_level || m->regex_kind != REGEX_NONE || m->needs_nfc || m->ignore_merges ||
        !m->byte_fallback || m->sp_has_bf_merge || m->sp_ascii_to_id[' '] < 0) {
        return;
    }
    bool letter_iso = true;
    for (int c = 0; c < 128; ++c) {
        if (is_ascii_letter((uint8_t)c)) {
            if (m->sp_ascii_to_id[c] < 0) { letter_iso = false; break; }
            for (int x = 0; x < 128; ++x) {
                if (!is_ascii_letter((uint8_t)x)) {
                    if (m->sp_can_merge[c][x]) { letter_iso = false; break; }
                    if (x != ' ' && m->sp_can_merge[x][c]) { letter_iso = false; break; }
                }
            }
            if (!letter_iso) break;
        }
    }
    m->sp_letter_isolated_ascii = letter_iso;

    for (int c = 0; c < 128; ++c) {
        m->sp_isolated_ascii_id[c] = -1;
        m->sp_punct_space_id[c] = -1;
        m->sp_self_only_ascii[c] = 0;
        if (m->added_first[c]) continue;
        int32_t cid = (m->sp_ascii_to_id[c] >= 0) ? m->sp_ascii_to_id[c] : m->byte_to_id[c];
        if (cid >= 0 && !m->sp_can_merge[c][' ']) {
            m->sp_punct_space_id[c] = cid;
        }
        bool any_l = false, any_r = false, any_ol = false, any_or = false;
        for (int x = 0; x < 129; ++x) {
            if (m->sp_can_merge[x][c]) {
                any_l = true;
                if (x != c) any_ol = true;
            }
            if (m->sp_can_merge[c][x]) {
                any_r = true;
                if (x != c) any_or = true;
            }
        }
        if (!any_l && !any_r && cid >= 0) {
            m->sp_isolated_ascii_id[c] = cid;
        } else if (!any_ol && !any_or && c != ' ' && m->sp_ascii_to_id[c] >= 0) {
            m->sp_self_only_ascii[c] = 1;
        }
    }

    SpAsciiPair *pairs = (SpAsciiPair *)malloc(128u * 128u * sizeof(SpAsciiPair));
    if (!pairs) return;
    for (int a = 0; a < 128; ++a) {
        int32_t ida = (m->sp_ascii_to_id[a] >= 0) ? m->sp_ascii_to_id[a] : m->byte_to_id[a];
        SpAsciiPair *row = pairs + (size_t)(a << 7);
        for (int b = 0; b < 128; ++b) {
            row[b].rank = UINT32_MAX;
            row[b].merged_id = -1;
            if (!m->sp_can_merge[a][b] || ida < 0) continue;
            int32_t idb = (m->sp_ascii_to_id[b] >= 0) ? m->sp_ascii_to_id[b] : m->byte_to_id[b];
            if (idb < 0) continue;
            uint32_t rk;
            int32_t mg;
            if (merges_find(&m->merges, ida, idb, &rk, &mg)) {
                row[b].rank = rk;
                row[b].merged_id = mg;
            }
        }
    }
    m->sp_ascii_pairs = pairs;
}
