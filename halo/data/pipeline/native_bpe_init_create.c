/* tokenizer.json BPE model builder (-O1). */
#include "native_bpe_internal.h"

static inline bool buf_eq_lit(const U8Buf *b, const char *lit) {
    size_t n = strlen(lit);
    return b->len == n && (n == 0 || memcmp(b->data, lit, n) == 0);
}

/* Parse tokenizer.json directly; verifies model BPE fields and added_tokens flags inline without Python json.loads. */
HALO_EXPORT void *bpe_create(
    const char *json_str,
    size_t json_len,
    const uint8_t *uclass_table,
    const uint8_t *nfc_detail_blob,
    size_t nfc_detail_len,
    int regex_kind,
    int is_byte_level,
    int needs_nfc,
    int num_threads
) {
    ensure_byte_level_inv();
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    m->uclass = (uint8_t *)malloc(0x110000);
    memcpy(m->uclass, uclass_table, 0x110000);
    if (needs_nfc && nfc_detail_blob && nfc_detail_len > 0) {
        load_nfc_detail_tables(m, nfc_detail_blob, nfc_detail_len);
    }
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
                    m->added_lits[m->added_count].id = (int32_t)added_id;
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

    /* Compute exact len(tokenizer) = vocab_count + added_tokens whose ID is not already occupied in vocab. */
    {
        int64_t max_vid = -1;
        for (size_t i = 0; i < m->vocab.cap; ++i) {
            if (m->vocab.slots[i].hash32 != 0 && m->vocab.slots[i].id > max_vid) {
                max_vid = m->vocab.slots[i].id;
            }
        }
        int64_t extra_added = 0;
        if (max_vid >= 0 && max_vid < (1 << 24) && m->added_count > 0) {
            size_t nbytes = (size_t)((max_vid + 8) >> 3);
            uint8_t *seen = (uint8_t *)calloc(nbytes, 1);
            if (seen) {
                for (size_t i = 0; i < m->vocab.cap; ++i) {
                    if (m->vocab.slots[i].hash32 != 0 && m->vocab.slots[i].id >= 0) {
                        uint32_t id = (uint32_t)m->vocab.slots[i].id;
                        seen[id >> 3] |= (uint8_t)(1u << (id & 7));
                    }
                }
                for (size_t i = 0; i < m->added_count; ++i) {
                    int32_t aid = m->added_lits[i].id;
                    if (aid < 0 || (int64_t)aid > max_vid || !(seen[(uint32_t)aid >> 3] & (1u << ((uint32_t)aid & 7)))) {
                        ++extra_added;
                    }
                }
                free(seen);
            }
        } else {
            for (size_t i = 0; i < m->added_count; ++i) {
                if ((int64_t)m->added_lits[i].id >= m->raw_vocab_count) ++extra_added;
            }
        }
        m->total_vocab_size = m->raw_vocab_count + extra_added;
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
        size_t est_m = (m->vocab.count * 5) / 3 + 1024;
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
