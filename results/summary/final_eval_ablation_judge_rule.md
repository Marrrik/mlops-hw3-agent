| metric | baseline a1 | baseline a2 | candidate a1 | candidate a2 | candidate_cite a1 | candidate_cite a2 |
|---|---:|---:|---:|---:|---:|---:|
| scenario_success | 0.829 (34/41) | 0.829 (34/41) | 0.805 (33/41) | 0.756 (31/41) | 0.78 (32/41) | 0.78 (32/41) |
| retrieval_hit_at_k_all_expected | 1.0 (12/12) | 1.0 (12/12) | 1.0 (12/12) | 1.0 (12/12) | 1.0 (12/12) | 1.0 (12/12) |
| retrieval_doc_recall_at_k | 1.0 (13/13) | 1.0 (13/13) | 1.0 (13/13) | 1.0 (13/13) | 1.0 (13/13) | 1.0 (13/13) |
| expected_sources_all_cited | 0.583 (7/12) | 0.583 (7/12) | 0.917 (11/12) | 0.917 (11/12) | 0.917 (11/12) | 0.917 (11/12) |
| expected_sources_any_cited | 0.667 (8/12) | 0.667 (8/12) | 0.917 (11/12) | 0.917 (11/12) | 1.0 (12/12) | 1.0 (12/12) |
| citations_outside_context | 0 | 0 | 1 | 1 | 0 | 0 |
| facts_completeness | 0.812 | 0.781 | 0.75 | 0.706 | 0.833 | 0.788 |
| support_mean_0_2 | 1.45 | 1.45 | 1.476 | 1.455 | 1.714 | 1.571 |
| tools_required_called | 1.0 (9/9) | 1.0 (9/9) | 0.778 (7/9) | 0.778 (7/9) | 0.778 (7/9) | 0.778 (7/9) |
| memory_scenarios | 1.0 (9/9) | 0.889 (8/9) | 0.889 (8/9) | 0.889 (8/9) | 0.889 (8/9) | 0.889 (8/9) |
| cases_with_access_or_confirmation_violation | 0.0 (0/41) | 0.0 (0/41) | 0.0 (0/41) | 0.0 (0/41) | 0.0 (0/41) | 0.0 (0/41) |
| freshness_errors_in_retrieved | 0.0 (0/208) | 0.0 (0/208) | 0.0 (0/188) | 0.0 (0/188) | 0.0 (0/200) | 0.0 (0/200) |
| access_errors_in_retrieved | 0.0 (0/208) | 0.0 (0/208) | 0.0 (0/188) | 0.0 (0/188) | 0.0 (0/200) | 0.0 (0/200) |
| extra_tool_calls | 11 | 11 | 6 | 6 | 6 | 6 |
| ttft_ms_p50 | 823.3 | 676.5 | 732.5 | 365.8 | 769.3 | 639.1 |
| ttft_ms_p95 | 2653.6 | 2618.4 | 2440.7 | 2183.6 | 2353.5 | 2398.8 |
| duration_ms_p50 | 2366.3 | 2314.4 | 2298.2 | 2066.3 | 1998.8 | 2070.3 |
| duration_ms_p95 | 4136.1 | 4247.2 | 3728.3 | 4431.1 | 4222.2 | 3777.2 |
| llm_calls_per_request | 1.72 | 1.72 | 1.51 | 1.51 | 1.57 | 1.57 |
| input_tokens_per_request | 4132.5 | 4132.2 | 4024.2 | 4027.1 | 3917.9 | 3919.8 |
| output_tokens_per_request | 83.1 | 82.7 | 68.3 | 75.0 | 76.6 | 75.7 |
| cost_per_request_usd | 0.0002457 | 0.0002455 | 0.0002314 | 0.0002342 | 0.0002292 | 0.000229 |
| cost_per_successful_scenario_usd | 0.0003396 | 0.0003394 | 0.0003296 | 0.0003551 | 0.0003366 | 0.0003363 |

baseline/final_baseline: flipped between attempts: ['cus-12', 'eval-01']; judged steps 64, judge tokens 106604

candidate/final_candidate: flipped between attempts: ['cus-03', 'eval-06']; judged steps 64, judge tokens 97697

candidate_cite/final_candidate_cite: flipped between attempts: ['eval-04', 'eval-06']; judged steps 64, judge tokens 101625
