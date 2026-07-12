// =============================================================
//  codec_host.h
//  CUKEX host 端通信消息编解码
//
//  与 device 端 codec_dev.cuh 对称:
//
//    device 写 HostData (device→host)        host 读 HostData
//    host   写 DeviceData (host→device)  ↔   device 读 DeviceData
//
//  本文件提供 host 视角的所有编解码原语 + 4 个 step 请求构造器。
// =============================================================
#pragma once
#include "host_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================
//  Layer 1: TLV
// =============================================================
bool          host_append_tlv(uint8_t* buf, uint32_t& offset, uint32_t max_len,
                              uint8_t type, const uint8_t* val, uint32_t vlen);

ParsedTlvSet  host_parse_tlv_set(const uint8_t* message, uint32_t bufLen);

// =============================================================
//  Layer 2: CommMessage
// =============================================================
bool host_pack_comm_message(uint8_t* buffer,
                            uint8_t  commID, uint32_t pseq, uint8_t ifmac,
                            CommTag  tag,    uint32_t messLen, uint32_t macNum);

UnpackedCommMessage host_unpack_comm_message(const volatile uint8_t* buffer);

// 取 slot->DeviceData 中 payload 写入起始指针 (BASE_HEADER_SIZE 之后)
void host_get_device_payload_ptr(uint8_t*& out_ptr, volatile CukexCommSlot* slot);

// =============================================================
//  Layer 3: Step 专用请求构造 (host → device)
// =============================================================

// INIT_HOST_REQ_1: prime + prime_hash + generator
uint32_t host_build_init_req(uint8_t* payload_buf,
                             const uint8_t* prime,      uint32_t prime_len,
                             const uint8_t* prime_hash, uint32_t prime_hash_len,
                             const uint8_t* generator,  uint32_t gen_len);

// DH_STEP_1_HOST_REQ: H(Dn0) + Hn3 (host 的挑战)
uint32_t host_build_dh_step1_req(uint8_t* payload_buf,
                                 const uint8_t* hash_of_Dn0, uint32_t hash_of_Dn0_len,
                                 const uint8_t* Hn3,         uint32_t Hn3_len);

// DH_STEP_2_HOST_REQ: Hn2
uint32_t host_build_dh_step2_req(uint8_t* payload_buf,
                                 const uint8_t* Hn2, uint32_t Hn2_len);

// DH_STEP_3_HOST_REQ: Hn1  (字段名 HASH_FOR_NEXT_DIALOG,
//                          长度 = PRIME_BYTES,同时是 host_pub_key 字节)
uint32_t host_build_dh_step3_req(uint8_t* payload_buf,
                                 const uint8_t* Hn1, uint32_t Hn1_len);

#ifdef __cplusplus
}
#endif
