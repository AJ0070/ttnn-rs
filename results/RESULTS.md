# Results

Blackhole P150 (p150b), tt-metal main b0001c82eb5, release build. Lines are the examples' own `RES` output.

## smoke: 16 ops vs Candle CPU

```
RES op add                shape [2, 64, 256] pcc 0.999996 max_abs 0.0263 OK
RES op mul                shape [2, 64, 256] pcc 0.999995 max_abs 0.0552 OK
RES op mul_scalar         shape [2, 64, 256] pcc 0.999994 max_abs 0.0039 OK
RES op gelu               shape [2, 64, 256] pcc 1.000001 max_abs 0.0161 OK
RES op silu               shape [2, 64, 256] pcc 1.000000 max_abs 0.0158 OK
RES op exp                shape [2, 64, 256] pcc 0.999987 max_abs 0.4325 OK
RES op softmax            shape [2, 64, 256] pcc 0.999697 max_abs 0.0035 OK
RES op matmul             shape [2, 64, 512] pcc 0.999970 max_abs 0.0393 OK
RES op linear+bias+gelu   shape [2, 64, 512] pcc 0.999973 max_abs 0.0511 OK
RES op layer_norm         shape [2, 64, 256] pcc 0.999996 max_abs 0.0243 OK
RES op rms_norm           shape [2, 64, 256] pcc 0.999988 max_abs 0.0504 OK
RES op embedding          shape [2, 64, 256] pcc 1.000000 max_abs 0.0078 OK
RES op reshape+permute    shape [2, 4, 64, 64] pcc 0.999994 max_abs 0.0078 OK
RES op sum(-1)            shape [2, 64, 1] pcc 0.999998 max_abs 0.1051 OK
RES op mean(-1)           shape [2, 64, 1] pcc 0.999998 max_abs 0.0004 OK
RES op sdpa(non-causal)   shape [1, 4, 128, 64] pcc 0.999732 max_abs 0.0366 OK
RES smoke ALL_OK
```

## bert: random weights, fused SDPA

```
RES bert b=8 s=128 layers=12 sdpa=true weights=random shape [8, 128, 768] pcc 0.999480 max_abs 0.1575 OK
RES timing open_ms 974 load_ms 546 tt_first_ms 4469.5 tt_ms 22.82 cpu_first_ms 5153.1 cpu_ms 4733.9 tokens_per_s_tt 44876 tokens_per_s_cpu 216
```

## bert: real checkpoint, explicit attention

```
RES bert b=8 s=128 layers=12 sdpa=false weights=real shape [8, 128, 768] pcc 0.998789 max_abs 0.9179 OK
RES timing open_ms 916 load_ms 578 tt_first_ms 1230.6 tt_ms 23.14 cpu_first_ms 4358.4 cpu_ms 4353.4 tokens_per_s_tt 44261 tokens_per_s_cpu 235
```

## bert: real checkpoint, fused SDPA

```
RES bert b=8 s=128 layers=12 sdpa=true weights=real shape [8, 128, 768] pcc 0.999019 max_abs 1.4003 OK
RES timing open_ms 925 load_ms 604 tt_first_ms 243.3 tt_ms 22.76 cpu_first_ms 4754.2 cpu_ms 4454.3 tokens_per_s_tt 44982 tokens_per_s_cpu 230
```

## qwen2: Qwen2.5-0.5B-Instruct greedy generation

```
RES qwen2 prompt_len 40 new 32 greedy_match 8/32 teacher_forced_top1 31/32 DIVERGE
RES ids_cpu 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,840,20772,304,1378,22870,3170,279,12884,374,6303,13,151645,198,151644,77091,198,785,12884,374,6303,1576,432,374,264,21844,315,279,39020,429,17066,389,9237,13,576,9237,594,16566,1136,10175,323,78735,288,279,39020,11,14381,432,311
RES ids_tt  151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,840,20772,304,1378,22870,3170,279,12884,374,6303,13,151645,198,151644,77091,198,785,12884,374,6303,1576,432,374,264,1102,315,279,71816,315,39020,553,13673,18730,304,279,9237,594,16566,11,7945,3015,37652,323,46403,18952,3341,13,1096
RES timing load_ms 5380 tt_first_step_ms 16222 tt_step_ms_warm 410.2 cpu_total_ms 7273 (device path re-runs the full sequence per token, no KV cache)
```

## qwen2_decode: Qwen2.5-0.5B-Instruct with KV cache (paged_update_cache + sdpa_decode), second process

```
RES qwen2_decode prompt_len 40 new 32 greedy_match 32/32 teacher_forced_top1 31/31 cache_vs_full 30/31 MATCH
RES ids_cpu 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,840,20772,304,1378,22870,3170,279,12884,374,6303,13,151645,198,151644,77091,198,785,12884,374,6303,1576,432,374,264,21844,315,279,39020,429,17066,389,9237,13,576,9237,594,16566,1136,10175,323,78735,288,279,39020,11,14381,432,311
RES ids_tt  151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,840,20772,304,1378,22870,3170,279,12884,374,6303,13,151645,198,151644,77091,198,785,12884,374,6303,1576,432,374,264,21844,315,279,39020,429,17066,389,9237,13,576,9237,594,16566,1136,10175,323,78735,288,279,39020,11,14381,432,311
RES decode_timing load_ms 5632 prefill_ms 386 first_decode_ms 281 decode_ms_warm 34.9 decode_tokens_per_s 28.7 teacher_forced_ms_warm 31.8 cpu_total_ms 6288
```
