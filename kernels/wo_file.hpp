#pragma once
// Binary format used by ergo_v2_lora.py. Local integer and float layout is little-endian.
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <cstring>
#include <string>
#include <vector>

namespace ergo_wo {
constexpr int kFirst=14, kLayers=39, kTP=4, kLocal=2048, kOut=8192, kR=2;
constexpr int kStride=kR*(kLocal+kOut), kCount=kLayers*kStride;
constexpr std::size_t kBytes=std::size_t(kCount)*sizeof(float);
static_assert(sizeof(float)==4, "Expected 32-bit floats");
inline std::uint32_t crc_step(std::uint32_t x, unsigned char c) {
    x ^= c;
    for (int i=0; i!=8; ++i) x=(x>>1) ^ ((0u-(x&1u)) & 0xEDB88320u);
    return x;
}
inline bool read_file(const std::string& path, int rank, const std::string& expected_set_id,
                      std::vector<float>& host, std::string& error) {
    host.clear(); error.clear();
    auto fail=[&](const char* msg) { error=msg; return false; };
    if (rank<0 || rank>=kTP || expected_set_id.size()!=32)
        return fail("Expected a rank in [0,3] and 32 lowercase hex digits of set_id");
    std::ifstream in(path, std::ios::binary|std::ios::ate);
    if (!in || in.tellg()!=static_cast<std::streamoff>(kBytes+64))
        return fail("Cannot open sidecar or unexpected size");
    in.seekg(0);
    unsigned char hdr[64];
    if (!in.read(reinterpret_cast<char*>(hdr),64)) return fail("Short sidecar header");
    std::uint32_t fields[10];
    std::memcpy(fields,hdr+8,40);
    const std::uint32_t expected[]={1,kTP,static_cast<std::uint32_t>(rank),kFirst,kLayers,
                                     kOut,kLocal,kR,kCount};
    if (std::memcmp(hdr,"ERGWOL01",8)!=0 || std::memcmp(fields,expected,sizeof(expected))!=0)
        return fail("Wrong format, dimensions, byte order or TP rank");
    constexpr char digits[]="0123456789abcdef";
    for (int i=0;i<16;++i)
        if (expected_set_id[2*i]!=digits[hdr[48+i]>>4] || expected_set_id[2*i+1]!=digits[hdr[48+i]&15])
            return fail("set_id mismatch across runs or layouts");
    std::vector<float> data(kCount);
    if (!in.read(reinterpret_cast<char*>(data.data()),kBytes)) return fail("Short sidecar payload");
    std::memset(hdr+44,0,4);
    std::uint32_t crc=0xFFFFFFFFu;
    for (unsigned char c: hdr) crc=crc_step(crc,c);
    auto bytes=reinterpret_cast<const unsigned char*>(data.data());
    for (std::size_t i=0;i<kBytes;++i) crc=crc_step(crc,bytes[i]);
    if ((~crc)!=fields[9]) return fail("Sidecar CRC mismatch");
    for (float v: data) if (!std::isfinite(v)) return fail("Non-finite sidecar coefficient");
    host.swap(data);
    return true;
}
} // namespace ergo_wo
