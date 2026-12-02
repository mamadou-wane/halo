/* Native C11 pre-tokenizer regex matchers and UAX #15 NFC / added-literal scanner. */
#include "native_bpe_internal.h"

/* Contraction matchers. */
static inline size_t match_contraction_ci(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline size_t match_contraction_cs(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

/* Exact greedy BPE on short symbol array (len <= 64). */
static inline bool match_added_at(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint8_t b = s[i];
    if (m->has_added_1byte && m->added_1byte[b]) return true;
    if (i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = (((uint32_t)b) << 8) | b1;
        if (m->added_2byte[pair >> 3] & (1u << (pair & 7))) {
            const uint8_t *arena = m->added_arena.data;
            for (size_t k = 0; k < m->added_count; ++k) {
                uint32_t l = m->added_lits[k].len;
                const uint8_t *lit = arena + m->added_lits[k].offset;
                if (l >= 2 && lit[0] == b && lit[1] == b1 && l <= len - i && bytes_eq(s + i, lit, l)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static inline bool has_added_from(const BpeModel *m, const uint8_t *s, size_t len, size_t start) {
    if (m->added_count == 0) return false;
    if (m->single_added_byte >= 0) {
        uint8_t target = (uint8_t)m->single_added_byte;
        size_t i = start;
        while (i < len) {
            const void *hit = memchr(s + i, target, len - i);
            if (!hit) return false;
            size_t pos = (size_t)((const uint8_t *)hit - s);
            if (match_added_at(m, s, len, pos)) return true;
            i = pos + 1;
        }
        return false;
    }
    for (size_t i = start; i < len; ++i) {
        if (m->added_first[s[i]] && match_added_at(m, s, len, i)) return true;
    }
    return false;
}

static int fallback_reason_tail(const BpeModel *m, const uint8_t *s, size_t len, size_t start, bool check_nfc) {
    if (has_added_from(m, s, len, start)) return 1;
    if (check_nfc) {
        size_t i = start;
        while (i < len) {
            if (s[i] < 0x80) { ++i; continue; }
            uint32_t cp = 0;
            i += decode_utf8(s + i, len - i, &cp);
            if (cp_raw(m, cp) & FLAG_UNASSIGNED_PY) return 3;
        }
    }
    return 2;
}

static inline int doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc) {
    bool do_nfc = check_nfc && m->needs_nfc;
    if (!do_nfc && m->single_added_byte >= 0) {
        return has_added_from(m, s, len, 0) ? 1 : 0;
    }
    if (do_nfc && m->single_added_byte >= 0) {
        uint64_t needle = (uint64_t)(uint8_t)m->single_added_byte * 0x0101010101010101ULL;
        size_t i = 0;
        bool prev_ccc = false;
        while (i < len) {
            while (i + 8 <= len) {
                uint64_t w;
                memcpy(&w, s + i, 8);
                uint64_t x = w ^ needle;
                if (((w & 0x8080808080808080ULL) == 0) &&
                    ((((x - 0x0101010101010101ULL) & ~x) & 0x8080808080808080ULL) == 0)) {
                    prev_ccc = false;
                    i += 8;
                    continue;
                }
                break;
            }
            if (i >= len) break;
            uint8_t b = s[i];
            if (b < 0x80) {
                prev_ccc = false;
                if (b == (uint8_t)m->single_added_byte && match_added_at(m, s, len, i)) return 1;
                ++i;
            } else {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                uint8_t raw = cp_raw(m, cp);
                if (raw & FLAG_UNASSIGNED_PY) return has_added_from(m, s, len, i) ? 1 : 3;
                bool cur_ccc = (raw & FLAG_CCC_NONZERO) != 0;
                if ((raw & FLAG_NFC_UNSAFE) || (cur_ccc && prev_ccc)) {
                    return fallback_reason_tail(m, s, len, i, true);
                }
                prev_ccc = cur_ccc;
            }
        }
        return 0;
    }
    if (m->added_count > 0 || do_nfc) {
        size_t i = 0;
        bool prev_ccc = false;
        while (i < len) {
            uint8_t f = m->scan_flag[s[i]];
            if (f == 0) { prev_ccc = false; ++i; continue; }
            if ((f & 1) && match_added_at(m, s, len, i)) return 1;
            if (do_nfc && (f & 2)) {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                uint8_t raw = cp_raw(m, cp);
                if (raw & FLAG_UNASSIGNED_PY) return has_added_from(m, s, len, i) ? 1 : 3;
                bool cur_ccc = (raw & FLAG_CCC_NONZERO) != 0;
                if ((raw & FLAG_NFC_UNSAFE) || (cur_ccc && prev_ccc)) {
                    return fallback_reason_tail(m, s, len, i, true);
                }
                prev_ccc = cur_ccc;
            } else {
                prev_ccc = false;
                ++i;
            }
        }
    }
    return 0;
}

static inline size_t consume_letters(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] < C_LU) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_letter(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t consume_not_s_l_n(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_OTHER) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_not_s_l_n(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t match_ws_cl_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    size_t cur = i, last_rn_end = i, prev_ws_start = i;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_SPACE) break;
            prev_ws_start = cur;
            ++cur;
            if (b == '\r' || b == '\n') last_rn_end = cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_SPACE) break;
            prev_ws_start = cur;
            cur += step;
        }
    }
    if (last_rn_end > i) return last_rn_end;
    if (cur < len && prev_ws_start > i) return prev_ws_start;
    return cur;
}

static inline size_t match_u_star_l_plus(const BpeModel *m, const uint8_t *s, size_t len, size_t p) {
    size_t cur = p, last_l_end = p;
    while (cur < len) {
        uint8_t b = s[cur], c;
        size_t step;
        if (b < 0x80) { c = ASCII_CLASS[b]; step = 1; }
        else { uint32_t cp = 0; step = decode_utf8(s + cur, len - cur, &cp); c = cp_class(m, cp); }
        if (is_upper_like(c)) {
            cur += step;
            if (is_lower_like(c)) last_l_end = cur;
        } else if (c == C_LL) {
            cur += step;
            while (cur < len) {
                uint8_t b2 = s[cur];
                if (b2 < 0x80) { if (ASCII_CLASS[b2] != C_LL) break; ++cur; }
                else {
                    uint32_t cp2 = 0;
                    size_t step2 = decode_utf8(s + cur, len - cur, &cp2);
                    if (!is_lower_like(cp_class(m, cp2))) break;
                    cur += step2;
                }
            }
            return cur;
        } else {
            break;
        }
    }
    return last_l_end;
}

static inline size_t match_u_plus_l_star(const BpeModel *m, const uint8_t *s, size_t len, size_t p) {
    size_t cur = p;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_LU) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_upper_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    if (cur == p) return p;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_LL) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_lower_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint8_t b0 = s[i];
    if (b0 < 0x80) {
        if (b0 == ' ' && i + 1 < len && s[i + 1] < 0x80 && ASCII_CLASS[s[i + 1]] >= C_LU) {
            return consume_letters(m, s, len, i + 2);
        }
        uint8_t c0 = ASCII_CLASS[b0];
        if (c0 >= C_LU) return consume_letters(m, s, len, i + 1);
        if (b0 == '\'') {
            size_t clen = match_contraction_ci(s + i, len - i);
            if (clen) return i + clen;
        }
        if (c0 == C_NUM) return i + 1;
        if (b0 != '\r' && b0 != '\n' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (ASCII_CLASS[b1] >= C_LU) return consume_letters(m, s, len, i + 2);
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
            }
        }
        if (b0 == ' ' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (ASCII_CLASS[b1] == C_OTHER) {
                    size_t cur = consume_not_s_l_n(m, s, len, i + 2);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_not_s_l_n(cp_class(m, cp1))) {
                    size_t cur = consume_not_s_l_n(m, s, len, n1);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            }
        }
        if (c0 == C_OTHER) {
            size_t cur = consume_not_s_l_n(m, s, len, i + 1);
            while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
            return cur;
        }
        return match_ws_cl_o200k(m, s, len, i);
    }
    uint32_t cp0 = 0;
    size_t n0 = i + decode_utf8(s + i, len - i, &cp0);
    uint8_t c0 = cp_class(m, cp0);
    if (is_letter(c0)) return consume_letters(m, s, len, n0);
    if (c0 == C_NUM) return n0;
    if (is_not_rn_l_n(cp0, c0) && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = consume_not_s_l_n(m, s, len, n0);
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
        return cur;
    }
    return match_ws_cl_o200k(m, s, len, i);
}

static inline size_t next_piece_o200k_impl(
    const BpeModel *m, const uint8_t *s, size_t len, size_t i, bool with_contractions, int max_digits
) {
    uint8_t b0 = s[i];
    uint32_t cp0;
    size_t n0;
    uint8_t c0;
    if (b0 < 0x80) { cp0 = b0; n0 = i + 1; c0 = ASCII_CLASS[b0]; }
    else { cp0 = 0; n0 = i + decode_utf8(s + i, len - i, &cp0); c0 = cp_class(m, cp0); }
    bool opt_prefix = is_not_rn_l_n(cp0, c0);

    {
        size_t end = 0;
        if (opt_prefix && n0 < len) {
            size_t e = match_u_star_l_plus(m, s, len, n0);
            if (e > n0) end = e;
        }
        if (end == 0) {
            size_t e = match_u_star_l_plus(m, s, len, i);
            if (e > i) end = e;
        }
        if (end > 0) {
            if (with_contractions) end += match_contraction_ci(s + end, len - end);
            return end;
        }
    }
    {
        size_t end = 0;
        if (opt_prefix && n0 < len) {
            size_t e = match_u_plus_l_star(m, s, len, n0);
            if (e > n0) end = e;
        }
        if (end == 0) {
            size_t e = match_u_plus_l_star(m, s, len, i);
            if (e > i) end = e;
        }
        if (end > 0) {
            if (with_contractions) end += match_contraction_ci(s + end, len - end);
            return end;
        }
    }
    if (c0 == C_NUM) {
        size_t cur = n0;
        int count = 1;
        while (count < max_digits && cur < len) {
            uint8_t b = s[cur];
            if (b < 0x80) { if (ASCII_CLASS[b] != C_NUM) break; ++cur; }
            else {
                uint32_t cp = 0;
                size_t step = decode_utf8(s + cur, len - cur, &cp);
                if (cp_class(m, cp) != C_NUM) break;
                cur += step;
            }
            ++count;
        }
        return cur;
    }
    if (cp0 == ' ' && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        if (is_not_s_l_n(cp_class(m, cp1))) {
            size_t cur = consume_not_s_l_n(m, s, len, n1);
            while (cur < len && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
            return cur;
        }
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = consume_not_s_l_n(m, s, len, n0);
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
        return cur;
    }
    return match_ws_cl_o200k(m, s, len, i);
}

static inline size_t consume_nums(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_NUM) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_NUM) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint32_t cp0 = 0;
    size_t n0 = i + decode_utf8(s + i, len - i, &cp0);
    uint8_t c0 = cp_class(m, cp0);
    if (cp0 == '\'') {
        size_t clen = match_contraction_cs(s + i, len - i);
        if (clen) return i + clen;
    }
    if (cp0 == ' ' && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        uint8_t c1 = cp_class(m, cp1);
        if (is_letter(c1)) return consume_letters(m, s, len, n1);
        if (c1 == C_NUM) return consume_nums(m, s, len, n1);
        if (is_not_s_l_n(c1)) return consume_not_s_l_n(m, s, len, n1);
    }
    if (is_letter(c0)) return consume_letters(m, s, len, n0);
    if (c0 == C_NUM) return consume_nums(m, s, len, n0);
    if (is_not_s_l_n(c0)) return consume_not_s_l_n(m, s, len, n0);
    size_t cur = i, prev_ws = i;
    while (cur < len) {
        uint32_t cp = 0;
        size_t step = decode_utf8(s + cur, len - cur, &cp);
        if (cp_class(m, cp) != C_SPACE) break;
        prev_ws = cur;
        cur += step;
    }
    if (cur < len && prev_ws > i) return prev_ws;
    return cur;
}


int bpe_doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc) {
    return doc_needs_fallback(m, s, len, check_nfc);
}

size_t bpe_next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_cl100k(m, s, len, i);
}
size_t bpe_next_piece_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_o200k_impl(m, s, len, i, true, 3);
}
size_t bpe_next_piece_tekken(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_o200k_impl(m, s, len, i, false, 1);
}
size_t bpe_next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_gpt2(m, s, len, i);
}
