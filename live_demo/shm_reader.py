"""Phase-4 shared-memory reader/writer for the IEC 61850 grid bridge.
Attaches to the POSIX shared memory the Phase-3 C subscriber creates
(/iec61850_grid_shm), WITHOUT modifying any published code.
SharedGrid = 184 bytes: mu[0..3] (44 each) + uint64 update_count @176.
"""
import mmap, struct, posix_ipc

SHM_NAME = "/iec61850_grid_shm"
SEM_NAME = "/iec61850_grid_sem"
SHM_SIZE = 184
MU_SIZE = 44
MU_OFFSET = {0: 0, 1: 44, 2: 88, 3: 132}
SVID = ["MU0_Grid", "MU1_PV", "MU2_BESS", "MU3_Load"]
_MU_FMT = "<8f2IHBx"

def _decode_mu(buf, off, idx):
    v = struct.unpack_from(_MU_FMT, buf, off)
    return {"svid": SVID[idx], "v_a": v[0], "v_b": v[1], "v_c": v[2], "v_n": v[3],
            "i_a": v[4], "i_b": v[5], "i_c": v[6], "i_n": v[7],
            "q_v": v[8], "q_i": v[9], "smp_cnt": v[10], "fresh": v[11]}

class GridSHM:
    def __init__(self, name=SHM_NAME, size=SHM_SIZE, create=False):
        flags = posix_ipc.O_CREAT if create else 0
        self.shm = posix_ipc.SharedMemory(name, flags=flags, size=size)
        self.map = mmap.mmap(self.shm.fd, size)
        self.shm.close_fd()

    def snapshot(self):
        """Copy the ENTIRE 184-byte region once, atomically w.r.t. our analysis.
        Returns bytes; decode from it so the live region can't change under us."""
        return self.map[0:SHM_SIZE]

    def read_mu(self, idx):
        return _decode_mu(self.map, MU_OFFSET[idx], idx)

    @staticmethod
    def mu_from_snap(snap, idx):
        return _decode_mu(snap, MU_OFFSET[idx], idx)

    def write_mu_voltages(self, idx, v_a, v_b, v_c):
        struct.pack_into("<3f", self.map, MU_OFFSET[idx], v_a, v_b, v_c)

    def read_update_count(self):
        return struct.unpack_from("<Q", self.map, 176)[0]

    def close(self):
        self.map.close()

if __name__ == "__main__":
    import sys
    g = GridSHM(name=sys.argv[1] if len(sys.argv) > 1 else SHM_NAME)
    print(f"[i] attached, update_count={g.read_update_count()}")
    for i in range(4):
        m = g.read_mu(i)
        print(f"  {m['svid']}: Va={m['v_a']:.1f} Ia={m['i_a']:.2f} smp={m['smp_cnt']} fresh={m['fresh']}")
    g.close()
