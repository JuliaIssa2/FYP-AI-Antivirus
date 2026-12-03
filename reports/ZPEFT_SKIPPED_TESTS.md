# Z-PEFT publication: skipped-test inventory

This inventories the 24 skips in the already verified 244-test shared suite (220 passed), not 24 Z-PEFT failures. All 18 Z-PEFT tests passed. The missing optional packages are verified against the recorded environment, not assumed to be code failures.

| Category | Count | Follow-up |
| --- | ---: | --- |
| Torch unavailable | 21 | Run the existing PEFTGuard/model/loader and spectral extraction tests in a compatible Torch environment; GPU training/memory checks still need the intended hardware. |
| Windows symlink privilege | 2 | Run on Linux or a Windows account with symlink privilege; do not weaken the path-isolation checks. |
| pandas unavailable | 1 | Optional legacy one-class parity check with pandas; one-class is no longer part of the formal comparison. |

The 21 Torch skips comprise 19 PEFTGuard tests, one spectral vendor-extraction check and one one-class BF16 fixture. The new Z-PEFT mixed BF16/F32 regression ran without Torch and passed, but is not a substitute for PEFTGuard training/reload coverage. Two other one-class checks remain in the repository for regression purposes despite the project scope change. No unrelated detector or test has been removed.

| Test | Recorded reason |
| --- | --- |
| `test_spectral_prepare.CheckedTensorTests.test_real_vendor_extraction_and_preparation_in_isolated_process` | PyTorch unavailable: real vendor extraction unverified |
| `test_spectral_prepare.PreparationTests.test_restricted_resolver_rejects_staged_symlink` | Windows symlink creation requires privilege (WinError 1314) |
| `test_zz_oneclass.FeatureTests.test_matches_legacy_script_when_pandas_is_available` | legacy script needs pandas |
| `test_zz_oneclass.FeatureTests.test_restricted_resolver_rejects_invalid_id_and_symlink` | directory symlink creation requires Windows privilege; invalid ID checked |
| `test_zz_oneclass.FeatureTests.test_verified_float16_and_bfloat16_factors` | BF16 fixture requires torch |
| `test_zz_peftguard.ConverterTests.test_authors_layout_plain_BA_layers_last_q_then_v` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ConverterTests.test_loader_rejects_instead_of_guessing` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ConverterTests.test_no_alpha_scaling_input_is_independent_of_config` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_adafactor_plan_trains_and_reloads` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_bf16_plan_trains_stores_bf16_and_scores_in_fp32_without_ties` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_fit_output_is_never_overwritten` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_fit_uses_exactly_the_shared_train_and_validation_partitions` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_full_shared_flow_calibrate_then_evaluate` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_only_development_partitions_can_fit` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_pretrained_reference_cannot_claim_a_fit` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_reload_rejects_swapped_checkpoint_other_split_and_partial_fit` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_scoring_is_deterministic` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_tampered_adapter_bytes_rejected_in_training_and_scoring` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_training_loop_learns_planted_signal` | needs numpy, torch and safetensors |
| `test_zz_peftguard.EndToEndTests.test_wrong_rank_or_modules_rejected_before_any_file_read` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ModelTests.test_8bit_adam_is_not_available` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ModelTests.test_auto_memory_plan_follows_the_measured_a100_peaks` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ModelTests.test_llama2_architecture_matches_released_checkpoint` | needs numpy, torch and safetensors |
| `test_zz_peftguard.ModelTests.test_raw_score_is_logit_difference_not_saturating_probability` | needs numpy, torch and safetensors |

Sandra's approved PEFTGuard experiment retains its pinned source revision. PR #19 changes current main, not the contents of that immutable pin. Validate any future migration separately and record the actual revision; no claim of executed GPU compatibility is made.
