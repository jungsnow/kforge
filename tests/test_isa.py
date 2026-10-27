import textwrap

from kforge.node.isa import inst_counts, parse_metadata, waves_per_simd

META = textwrap.dedent("""\
    \t.amdgpu_metadata
    ---
    amdhsa.kernels:
      - .agpr_count:     109
        .args:
          - .address_space:  global
            .name:           q
            .offset:         0
            .size:           8
            .value_kind:     global_buffer
        .group_segment_fixed_size: 65536
        .max_flat_workgroup_size: 256
        .name:           _ZN12_GLOBAL__N_125sparse_mla_prefill_kernelILi2EEEvPKtS2_lPKiS4_Ptif
        .private_segment_fixed_size: 0
        .sgpr_count:     30
        .sgpr_spill_count: 0
        .vgpr_count:     256
        .vgpr_spill_count: 0
        .wavefront_size: 64
      - .agpr_count:     0
        .args:           []
        .group_segment_fixed_size: 0
        .max_flat_workgroup_size: 64
        .name:           merge_kernel
        .private_segment_fixed_size: 16
        .sgpr_count:     12
        .sgpr_spill_count: 0
        .vgpr_count:     40
        .vgpr_spill_count: 3
        .wavefront_size: 64
    amdhsa.target:   amdgcn-amd-amdhsa--gfx942
    amdhsa.version:
      - 1
      - 2
    ...
    \t.end_amdgpu_metadata
""")

ASM = textwrap.dedent("""\
    merge_kernel:                           ; @merge_kernel
    \ts_load_dwordx2 s[0:1], s[4:5], 0x0
    \tv_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]
    \tv_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]
    \tds_read_b128 v[8:11], v1
    \tscratch_store_dword off, v2, s0
    \ts_waitcnt vmcnt(0)
    \tv_accvgpr_read_b32 v3, a0
    .Lfunc_end0:
""")


def test_parse_metadata_keeps_kernel_level_keys_only():
    k = parse_metadata(META)
    assert set(k) == {"_ZN12_GLOBAL__N_125sparse_mla_prefill_kernelILi2EEEvPKtS2_lPKiS4_Ptif", "merge_kernel"}
    p = k["_ZN12_GLOBAL__N_125sparse_mla_prefill_kernelILi2EEEvPKtS2_lPKiS4_Ptif"]
    assert p == {"vgpr": 256, "agpr": 109, "sgpr": 30, "vgpr_spill": 0, "sgpr_spill": 0, "lds": 65536,
                 "scratch": 0, "threads": 256}
    assert k["merge_kernel"]["vgpr_spill"] == 3 and k["merge_kernel"]["scratch"] == 16


def test_waves_per_simd():
    assert waves_per_simd("gfx942", vgpr=256, agpr=128, lds=65536, threads=256) == 1
    # .vgpr_count already includes the AGPRs: checkpoint 01 is 256 VGPR + 34 AGPR = 290, one wave per SIMD; a
    # 420-register kernel (256 + 164) still runs one wave, and 256 in total (e.g. 192 + 64) allows two.
    assert waves_per_simd("gfx942", vgpr=290, agpr=34, lds=65536, threads=256) == 1
    assert waves_per_simd("gfx942", vgpr=420, agpr=164, lds=65536, threads=256) == 1
    assert waves_per_simd("gfx942", vgpr=256, agpr=64, lds=32768, threads=256) == 2
    assert waves_per_simd("gfx942", vgpr=128, agpr=0, lds=0, threads=256) == 4
    assert waves_per_simd("gfx942", vgpr=64, agpr=0, lds=0, threads=256) == 8
    assert waves_per_simd("gfx950", vgpr=128, agpr=0, lds=65536, threads=256) == 2


def test_inst_counts():
    c = inst_counts(ASM)["merge_kernel"]
    assert (c["mfma"], c["lds_read"], c["scratch"], c["waitcnt"], c["agpr_copy"]) == (2, 1, 1, 1, 1)


def _asm(d, device: str, host: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel-hip-amdgcn-amd-amdhsa-gfx942.s").write_text(device)
    (d / "kernel-host-x86_64-unknown-linux-gnu.s").write_text(host)
    return d


def test_code_sha_ignores_comments_paths_and_the_module_name(tmp_path):
    from kforge.node.isa import code_sha
    dev = ("\t.file\t\"/root/kforge-cache/aaa/src/kernel.cu\"\n"
           "\tv_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3] ; acc\n")
    host = "\t.ident\t\"clang 22\"\nPyInit_kf_0123456789abcdef:\n\tret  # done\n"
    a = code_sha(_asm(tmp_path / "a", dev, host), "gfx942")
    dev_b = dev.replace("aaa", "bbb").replace("; acc", "; renamed accumulator")
    host_b = host.replace("0123456789abcdef", "fedcba9876543210").replace("# done", "# other comment")
    b = code_sha(_asm(tmp_path / "b", dev_b, host_b), "gfx942")
    c = code_sha(_asm(tmp_path / "c", dev.replace("v[6:7]", "v[8:9]"), host), "gfx942")
    assert a and a == b and a != c


def test_code_sha_needs_both_assembly_files(tmp_path):
    from kforge.node.isa import code_sha
    d = tmp_path / "only_device"
    d.mkdir()
    (d / "kernel-hip-amdgcn-amd-amdhsa-gfx942.s").write_text("s_endpgm\n")
    assert code_sha(d, "gfx942") == ""


def test_host_normalization_drops_build_specific_bits_but_keeps_real_code():
    from kforge.node.isa import _normalized
    def host(line_no, handle, path):
        return (f'\tmovl\t${line_no}, %edx                      # imm = 0x15A\n'
                '\tcallq\t_ZN3c106detail14torchCheckFailEPKcS2_jS2_@PLT\n'
                f'\tmovq\t__hip_gpubin_handle_{handle}(%rip), %rdi\n'
                '\tmovl\t$256, %edx\n\tcallq\t_ZN3c104someOtherFunction@PLT\n'
                f'.L.str:\n\t.asciz\t"/root/kforge-cache/{path}/src/kernel.cu"\n'
                '\t.section\t.hip_fatbin,"a",@progbits\n\t.asciz\t"__CLANG_OFFLOAD_BUNDLE__\\002blob"\n'
                '\t.text\n\tret\n')
    a = _normalized(host(346, "16b7d6c36a1b14c6", "a" * 24), "#", host=True)
    b = _normalized(host(344, "42bf369619bf052", "b" * 24), "#", host=True)
    assert a == b
    assert "$256, %edx" in a                       # an immediate that is not a check's line stays
    assert "ret" in a and "blob" not in a
