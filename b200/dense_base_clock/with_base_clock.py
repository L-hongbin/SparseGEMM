"""Run a command on one CUDA GPU at the PerfWorks base or turbo clock setting."""

import argparse
import ctypes as ct
import os
import signal
import subprocess
import sys

import pynvml as nvml


# nvperf_target.h uses the offset through the final field (excluding tail padding).
class Header(ct.Structure):
    _fields_ = [("size", ct.c_size_t), ("reserved", ct.c_void_p)]


class DeviceCount(Header):
    _fields_ = [("count", ct.c_size_t)]


class PciId(ct.Structure):
    _fields_ = [("domain", ct.c_uint32), ("bus", ct.c_uint16), ("device", ct.c_uint16)]


class PciIds(Header):
    _fields_ = [("ids", ct.POINTER(PciId)), ("count", ct.c_size_t)]


class ClockStatus(Header):
    _fields_ = [("index", ct.c_size_t), ("status", ct.c_uint), ("level", ct.c_uint)]


class ClockSetting(Header):
    _fields_ = [("index", ct.c_size_t), ("setting", ct.c_uint)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("base", "turbo"), default="base")
    parser.add_argument("gpu", type=int, help="physical GPU index from nvidia-smi")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("provide a benchmark or profiler command")

    nvml.nvmlInit()
    device = nvml.nvmlDeviceGetHandleByIndex(args.gpu)
    pci = nvml.nvmlDeviceGetPciInfo(device)
    uuid = nvml.nvmlDeviceGetUUID(device)
    cuda = ct.CDLL("libcuda.so.1")
    if cuda.cuInit(0):
        raise RuntimeError("cuInit failed")
    lib = ct.CDLL("libnvperf_target.so")

    def call(name, params, last_field):
        field = getattr(type(params), last_field)
        params.size = field.offset + field.size
        code = getattr(lib, "NVPW_" + name)(ct.byref(params))
        if code:
            raise RuntimeError(f"NVPW_{name} returned {code}")

    call("InitializeTarget", Header(), "reserved")
    call("CUDA_LoadDriver", Header(), "reserved")
    devices = DeviceCount()
    call("GetDeviceCount", devices, "count")
    ids = (PciId * devices.count)()
    buses = PciIds(ids=ids, count=devices.count)
    call("Device_GetPciBusIds", buses, "count")
    index = next(i for i, b in enumerate(ids)
                 if (b.domain, b.bus, b.device) == (pci.domain, pci.bus, pci.device))

    def clock_status():
        params = ClockStatus(index=index)
        call("Device_GetClockStatus", params, "level")
        return params.status, params.level

    def set_clock(setting):
        call("Device_SetClockSetting", ClockSetting(index=index, setting=setting), "setting")

    initial = clock_status()
    if initial[0] not in (2, 3, 5):  # BOOST_ENABLED, BOOST_DISABLED, UNLOCKED
        raise RuntimeError(f"GPU already locked or clock status unknown: {initial}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    print(f"{uuid} initial clock state {initial}", file=sys.stderr, flush=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    # nvperf_target.h defines clock levels 1/2 and the corresponding settings 2/3.
    level = 1 if args.level == "base" else 2
    set_clock(level + 1)
    try:
        active = clock_status()
        if active != (4, level) and not (level == 1 and active == (1, 1)):
            raise RuntimeError(f"could not verify {args.level} clock lock: {active}")
        print(f"{uuid} requested {args.level}, clock state {active}", file=sys.stderr, flush=True)
        return subprocess.run(args.command, env=env).returncode
    finally:
        set_clock(1)  # NVPW_DEVICE_CLOCK_SETTING_DEFAULT
        restored = clock_status()
        # On B200 DEFAULT releases the lock but can retain the last selected level.
        if restored[0] == initial[0] and restored[1] != initial[1] and initial[1] in (1, 2):
            try:
                set_clock(initial[1] + 1)
            finally:
                set_clock(1)
            restored = clock_status()
        print(f"{uuid} restored clock state {restored}", file=sys.stderr, flush=True)
        if restored != initial:
            raise RuntimeError(f"clock state differed after restore: {initial} -> {restored}")


if __name__ == "__main__":
    sys.exit(main())
