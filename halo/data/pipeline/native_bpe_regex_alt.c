/* Native C11 pre-tokenizer regex matchers for O200K, Tekken, and GPT-2 ByteLevel models. */
#include "native_bpe_internal.h"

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

static inline size_t consume_letters(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (!is_ascii_letter(b)) break;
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

static inline size_t match_ws_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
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
        if (b < 0x80) {
            c = ASCII_CLASS[b];
            step = 1;
        } else {
            uint32_t cp = 0;
            step = decode_utf8(s + cur, len - cur, &cp);
            c = cp_class(m, cp);
        }
        if (is_upper_like(c)) {
            cur += step;
            if (is_lower_like(c)) last_l_end = cur;
        } else if (c == C_LL) {
            cur += step;
            while (cur < len) {
                uint8_t b2 = s[cur];
                if (b2 < 0x80) {
                    if (ASCII_CLASS[b2] != C_LL) break;
                    ++cur;
                } else {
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
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_LU) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_upper_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    if (cur == p) return p;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_LL) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_lower_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static size_t next_piece_o200k_impl(
    const BpeModel *m, const uint8_t *s, size_t len, size_t i, bool with_contractions, int max_digits
) {
    uint8_t b0 = s[i];
    uint32_t cp0;
    size_t n0;
    uint8_t c0;
    if (b0 < 0x80) {
        cp0 = b0;
        n0 = i + 1;
        c0 = ASCII_CLASS[b0];
    } else {
        cp0 = 0;
        n0 = i + decode_utf8(s + i, len - i, &cp0);
        c0 = cp_class(m, cp0);
    }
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
            if (b < 0x80) {
                if (ASCII_CLASS[b] != C_NUM) break;
                ++cur;
            } else {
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
    return match_ws_o200k(m, s, len, i);
}

static inline size_t consume_nums(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_NUM) break;
            ++cur;
        } else {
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

size_t bpe_next_piece_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_o200k_impl(m, s, len, i, true, 3);
}
size_t bpe_next_piece_tekken(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_o200k_impl(m, s, len, i, false, 1);
}
size_t bpe_next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_gpt2(m, s, len, i);
}
