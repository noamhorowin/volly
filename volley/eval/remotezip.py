"""Read individual members of a huge remote ZIP (HTTP Range requests), without downloading it all."""
import struct, zlib, urllib.request

class RemoteZip:
    def __init__(self, url):
        self.url = url
        self.size = self._size()
        self._read_central_directory()

    def _get(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def _size(self):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Range"].split("/")[-1])

    def _read_central_directory(self):
        tail = self._get(self.size - 70000, self.size - 1)
        i = tail.rfind(b"PK\x05\x06")
        cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
        j = tail.rfind(b"PK\x06\x06")                       # zip64 end record
        if j != -1:
            cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
        cd = self._get(cd_off, cd_off + cd_size - 1)
        self.entries, p = {}, 0
        while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            (method,) = struct.unpack("<H", cd[p + 10:p + 12])
            csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
            nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
            (off,) = struct.unpack("<I", cd[p + 42:p + 46])
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
            q = 0                                           # zip64 extra field
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals, k = [], q + 4
                    for need in (usize == 0xFFFFFFFF, csize == 0xFFFFFFFF, off == 0xFFFFFFFF):
                        if need:
                            vals.append(struct.unpack("<Q", extra[k:k + 8])[0]); k += 8
                    it = iter(vals)
                    if usize == 0xFFFFFFFF: usize = next(it)
                    if csize == 0xFFFFFFFF: csize = next(it)
                    if off == 0xFFFFFFFF: off = next(it)
                q += 4 + hlen
            self.entries[name] = (method, csize, usize, off)
            p += 46 + nlen + elen + clen

    def read(self, name):
        method, csize, usize, off = self.entries[name]
        hdr = self._get(off, off + 29)
        nlen, elen = struct.unpack("<HH", hdr[26:30])
        start = off + 30 + nlen + elen
        data = self._get(start, start + csize - 1) if csize else b""
        return data if method == 0 else zlib.decompress(data, -15)
