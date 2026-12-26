import json
import os
from pathlib import Path

from biostitch.config import selection
from biostitch.training import DNALLMLightning, pl
from biostitch.weights import apply_adapter, save_adapter, select


def model(config):
    if config["dna_model_type"] == "evo2":
        os.environ["EVO2_LOCAL_PATH"] = config["evo2_path"]
    pl.seed_everything(config["seed"], workers=True)
    return DNALLMLightning(config)


def train_stage(config):
    stage = config["stage"]
    folder = Path(config["output_dir"])
    case = config["case"]
    module = model(config)
    if stage == 2:
        apply_adapter(module, folder / "warmup.safetensors", case, 1)
    strategy = config["strategy"]
    if strategy == "deepspeed_stage_2":
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2,
            offload_optimizer=False,
            allgather_bucket_size=500_000_000,
            reduce_bucket_size=500_000_000,
        )
    ckpt = pl.callbacks.ModelCheckpoint(
        dirpath=folder / f"stage{stage}",
        filename="stage1-{epoch:02d}-{stage1_loss:.4f}"
        if stage == 1
        else "best-{epoch:02d}-val_f1{val/f1:.4f}",
        auto_insert_metric_name=False,
        monitor="stage1_loss" if stage == 1 else "val/f1",
        mode="min" if stage == 1 else "max",
        save_top_k=config["save_top_k"],
        save_last=config["test_final_ckpt"],
        save_on_train_epoch_end=True if stage == 1 else None,
    )
    trainer = pl.Trainer(
        default_root_dir=folder,
        accelerator=config["accelerator"],
        devices=config["devices"],
        max_epochs=config["max_epochs"],
        precision=config["precision"],
        strategy=strategy,
        accumulate_grad_batches=config["grad_accum"],
        val_check_interval=config["val_check_interval"],
        num_sanity_val_steps=config["num_sanity_val_steps"],
        logger=pl.loggers.CSVLogger(str(folder), name=f"logs-stage{stage}"),
        callbacks=[ckpt, pl.callbacks.LearningRateMonitor(logging_interval="step")],
        log_every_n_steps=10,
        enable_progress_bar=False,
    )
    trainer.fit(module)
    if stage == 1:
        if config["max_epochs"] != 1:
            raise ValueError("The warm-up recipe has exactly one epoch.")
        if trainer.is_global_zero:
            save_adapter(select(module.state_dict(), 1), folder / "warmup.safetensors", case, 1)
        return

    strict = selection(case) == "last"

    best = ckpt.best_model_path
    chosen = ckpt.last_model_path if strict else best
    if not best or not chosen or not Path(best).exists() or not Path(chosen).exists():
        raise RuntimeError("Missing selected checkpoint. Refusing to substitute a different epoch.")
    module.hp.test_output_csv = str(folder / ("best_diagnostic.csv" if strict else "predictions.csv"))
    trainer.test(module, ckpt_path=best)
    if strict:
        module.hp.test_output_csv = str(folder / "predictions.csv")
        trainer.test(module, ckpt_path=chosen)
    if trainer.is_global_zero:
        save_adapter(select(module.state_dict(), 2), folder / "adapter.safetensors", case, 2)
        (folder / "selected.json").write_text(
            json.dumps(
                {"case": case, "selection": selection(case), "checkpoint": Path(chosen).name}, indent=2
            )
            + "\n"
        )


def evaluate(config, adapter):
    module = model(config)
    apply_adapter(module, adapter, config["case"], 2)
    folder = Path(config["output_dir"])
    module.hp.test_output_csv = str(folder / "predictions.csv")
    trainer = pl.Trainer(
        default_root_dir=folder,
        accelerator=config["accelerator"],
        devices=1,
        precision=config["precision"],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.test(module)


if __name__ == "__main__":
    import sys

    train_stage(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
