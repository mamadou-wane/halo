/* Thrift compact protocol varint & Parquet page header parser (-O0). */
#include "native_parquet_internal.h"

static bool thrift_skip(const uint8_t *buf, size_t end, size_t *pos, uint8_t ftype, int depth) {
    if (depth > 16) return false;
    uint64_t v = 0;
    switch (ftype) {
        case 1:
        case 2:
            return true;
        case 3:
            if (*pos + 1 > end) return false;
            *pos += 1;
            return true;
        case 4:
        case 5:
        case 6:
            return rd_varint(buf, end, pos, &v);
        case 7:
            if (*pos + 8 > end) return false;
            *pos += 8;
            return true;
        case 8:
            if (!rd_varint(buf, end, pos, &v)) return false;
            if (v > end - *pos) return false;
            *pos += (size_t)v;
            return true;
        case 9:
        case 10: {
            if (*pos >= end) return false;
            uint8_t b = buf[(*pos)++];
            uint64_t sz = b >> 4;
            uint8_t et = b & 0x0Fu;
            if (sz == 15 && !rd_varint(buf, end, pos, &sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, et, depth + 1)) return false;
            }
            return true;
        }
        case 11: {
            uint64_t sz = 0;
            if (!rd_varint(buf, end, pos, &sz)) return false;
            if (sz == 0) return true;
            if (*pos >= end) return false;
            uint8_t kv = buf[(*pos)++];
            for (uint64_t i = 0; i < sz; ++i) {
                if (!thrift_skip(buf, end, pos, kv >> 4, depth + 1)) return false;
                if (!thrift_skip(buf, end, pos, kv & 0x0Fu, depth + 1)) return false;
            }
            return true;
        }
        case 12: {
            int64_t fid = 0;
            while (*pos < end) {
                uint8_t b = buf[(*pos)++];
                if (b == 0) return true;
                uint8_t delta = b >> 4;
                uint8_t t = b & 0x0Fu;
                if (delta == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    fid = zigzag_i64(v);
                } else {
                    fid += delta;
                }
                (void)fid;
                if (!thrift_skip(buf, end, pos, t, depth + 1)) return false;
            }
            return false;
        }
        default:
            return false;
    }
}

bool pq_parse_page_header(const uint8_t *buf, size_t end, size_t *pos, PageDesc *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    out->encoding = -1;
    out->def_encoding = -1;
    int64_t fid = 0;
    uint64_t v = 0;
    while (*pos < end) {
        uint8_t b = buf[(*pos)++];
        if (b == 0) {
            out->data_offset = *pos;
            return out->page_type >= 0 && out->uncomp_size >= 0 && out->comp_size >= 0 && out->num_values >= 0;
        }
        uint8_t delta = b >> 4;
        uint8_t t = b & 0x0Fu;
        if (delta == 0) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            fid = zigzag_i64(v);
        } else {
            fid += delta;
        }
        if ((fid == 1 || fid == 2 || fid == 3) && t == 5) {
            if (!rd_varint(buf, end, pos, &v)) return false;
            int64_t iv = zigzag_i64(v);
            if (iv < 0 || iv > INT32_MAX) return false;
            if (fid == 1) out->page_type = (int32_t)iv;
            else if (fid == 2) out->uncomp_size = (int32_t)iv;
            else out->comp_size = (int32_t)iv;
        } else if (fid == 5 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2 || sfid == 3) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else if (sfid == 2) out->encoding = (int32_t)iv;
                    else out->def_encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else if (fid == 7 && t == 12) {
            int64_t sfid = 0;
            while (*pos < end) {
                uint8_t sb = buf[(*pos)++];
                if (sb == 0) break;
                uint8_t sd = sb >> 4;
                uint8_t st = sb & 0x0Fu;
                if (sd == 0) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    sfid = zigzag_i64(v);
                } else {
                    sfid += sd;
                }
                if ((sfid == 1 || sfid == 2) && st == 5) {
                    if (!rd_varint(buf, end, pos, &v)) return false;
                    int64_t iv = zigzag_i64(v);
                    if (iv < 0 || iv > INT32_MAX) return false;
                    if (sfid == 1) out->num_values = (int32_t)iv;
                    else out->encoding = (int32_t)iv;
                } else {
                    if (!thrift_skip(buf, end, pos, st, 1)) return false;
                }
            }
        } else {
            if (!thrift_skip(buf, end, pos, t, 1)) return false;
        }
    }
    return false;
}

/* Fast bounds-checked Snappy decompressor with 16-byte/8-byte wild-copy fast paths. */
