TASKS = {"vec": "variant_effect_coding", "non_snv": "variant_effect_non_snv", "kegg": "kegg"}
CASES = {
    f"{task}-{encoder}-{size}": (task, encoder, size)
    for task in TASKS
    for encoder in (("nt", "evo2") if task == "kegg" else ("nt",))
    for size in ("1.7b", "4b")
}


def settings(case, stage):

    task, encoder, size = CASES[case]
    kegg = task == "kegg"
    micro = 2 if size == "1.7b" and not kegg else 1
    devices = 1 if kegg else 4
    return dict(
        case=case,
        dataset_type=TASKS[task],
        stage=stage,
        seed=23,
        dna_model_type=encoder,
        dna_fusion_mode="dual_delta",
        single_dna_source="mid",
        dna_model_finetune=False,
        use_lora=True,
        lora_r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        cross_attn_dropout=0.0,
        gate_init=0.1,
        dna_scale_init=1.0,
        gate_clamp=3.0,
        max_length_dna=2048,
        truncate_dna_per_side=1024,
        max_length_text=2048 if kegg else (256 if stage == 1 else 1024),
        max_new_tokens={"vec": 64, "non_snv": 512, "kegg": 800}[task],
        batch_size=8 if stage == 1 else micro,
        eval_batch_size=micro,
        num_workers=4,
        devices=devices,
        grad_accum=8 if kegg else 16 // (devices * micro),
        max_epochs=1 if stage == 1 else 6,
        save_top_k=1 if stage == 1 else 3,
        lr=5e-5,
        weight_decay=0.01,
        lr_schedule="cosine",
        warmup_ratio=0.05,
        cross_attn_lr_mult=10.0,
        aux_loss_type="none" if stage == 1 else "ablation_margin",
        aux_loss_weight=0.0 if stage == 1 else 0.05,
        aux_margin=0.5,
        precision="bf16-mixed",
        strategy="deepspeed_stage_2",
        scoring="loose",
        decoding="auto",
        merge_val_test_set=kegg,
        test_final_ckpt=(stage == 2 and not kegg),
        num_sanity_val_steps=2,
        val_check_interval=1.0,
        cache_dir=None,
    )


def selection(case):
    return "best" if CASES[case][0] == "kegg" else "last"
