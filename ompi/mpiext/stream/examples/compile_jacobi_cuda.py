#!/usr/bin/env python3
"""Compile the Jacobi CUDA source to an embedded PTX header, without a GPU.

Uses the toolkit's NVRTC library; no CUDA driver calls, nvcc, or third-party
Python packages are needed. The benchmark itself links only the CUDA driver.
"""
# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
# $COPYRIGHT$
# $HEADER$
# SPDX-License-Identifier: BSD-3-Clause-Open-MPI
import argparse
import ctypes as ct
import ctypes.util
import json
from pathlib import Path


def compile_ptx(source, library, architecture):
    """Use NVRTC's checked C interface and preserve diagnostics on failure."""
    nvrtc = ct.CDLL(library or ctypes.util.find_library('nvrtc') or 'libnvrtc.so')
    signatures = {
        'nvrtcGetErrorString': ([ct.c_int], ct.c_char_p),
        'nvrtcVersion': ([ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)], ct.c_int),
        'nvrtcGetNumSupportedArchs': ([ct.POINTER(ct.c_int)], ct.c_int),
        'nvrtcGetSupportedArchs': ([ct.POINTER(ct.c_int)], ct.c_int),
        'nvrtcCreateProgram': ([ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p,
                                ct.c_int, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p)], ct.c_int),
        'nvrtcCompileProgram': ([ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)], ct.c_int),
        'nvrtcGetProgramLogSize': ([ct.c_void_p, ct.POINTER(ct.c_size_t)], ct.c_int),
        'nvrtcGetProgramLog': ([ct.c_void_p, ct.c_void_p], ct.c_int),
        'nvrtcGetPTXSize': ([ct.c_void_p, ct.POINTER(ct.c_size_t)], ct.c_int),
        'nvrtcGetPTX': ([ct.c_void_p, ct.c_void_p], ct.c_int),
        'nvrtcDestroyProgram': ([ct.POINTER(ct.c_void_p)], ct.c_int),
    }
    for name, (args, result) in signatures.items():
        function = getattr(nvrtc, name)
        function.argtypes, function.restype = args, result

    def check(result):
        """NVRTC failures must fail the build, never emit a partial PTX header."""
        if result:
            raise RuntimeError(nvrtc.nvrtcGetErrorString(result).decode())

    major, minor, count = ct.c_int(), ct.c_int(), ct.c_int()
    check(nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    check(nvrtc.nvrtcGetNumSupportedArchs(ct.byref(count)))
    architectures = (ct.c_int * count.value)()
    check(nvrtc.nvrtcGetSupportedArchs(architectures))
    if architecture is None:
        architecture = min(arch for arch in architectures if arch >= 60)
    options = ['--gpu-architecture=compute_' + str(architecture), '--std=c++11', '--fmad=false']
    program = ct.c_void_p()
    check(nvrtc.nvrtcCreateProgram(ct.byref(program), source.read_bytes(),
                                  source.name.encode(), 0, None, None))
    try:
        encoded = (ct.c_char_p * len(options))(*(option.encode() for option in options))
        result = nvrtc.nvrtcCompileProgram(program, len(options), encoded)
        length = ct.c_size_t()
        check(nvrtc.nvrtcGetProgramLogSize(program, ct.byref(length)))
        log = ct.create_string_buffer(length.value)
        check(nvrtc.nvrtcGetProgramLog(program, log))
        if log.value:
            print(log.value.decode(), end='')
        check(result)
        check(nvrtc.nvrtcGetPTXSize(program, ct.byref(length)))
        ptx = ct.create_string_buffer(length.value)
        check(nvrtc.nvrtcGetPTX(program, ptx))
        print('NVRTC %d.%d: %s' % (major.value, minor.value, ' '.join(options)))
        return ptx.value.decode(), architecture
    finally:
        check(nvrtc.nvrtcDestroyProgram(ct.byref(program)))


def main():
    """Write a standalone executable's embedded module, not a runtime file path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--nvrtc-library', help='Path to libnvrtc if not on the loader search path')
    parser.add_argument('--arch', type=int, help='PTX target capability, e.g. 80; default: lowest supported >=60')
    args = parser.parse_args()
    ptx, architecture = compile_ptx(args.source, args.nvrtc_library, args.arch)
    args.output.write_text('/* Generated from jacobi_cuda_kernels.cu; do not edit. */\n'
                           '#define JACOBI_CUDA_MIN_ARCH %d\n' % architecture +
                           'static const char jacobi_cuda_ptx[] =\n' +
                           '\n'.join(json.dumps(line) for line in ptx.splitlines(keepends=True)) + ';\n')


if __name__ == '__main__':
    main()
