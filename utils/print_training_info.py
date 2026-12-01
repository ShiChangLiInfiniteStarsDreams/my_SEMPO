def _print_info(
    self,
    train_loader,
    epoch=None,
    batch_idx=None,
    loss=None,
    start_time=None,
):
    import os
    import time

    # 分布式训练时仅由本机 rank 0 打印
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return

    # if epoch is None:
    #     train_data = getattr(train_loader, "dataset", None)
    #     try:
    #         train_samples = len(train_data)
    #     except (TypeError, AttributeError):
    #         train_samples = "unknown"

        train_batches = len(train_loader)
        batch_size = getattr(train_loader, "batch_size", None)
        if batch_size is None:
            batch_size = getattr(self.args, "batch_size", "unknown")

        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        print("=" * 72, flush=True)
        print(f"Device: {self.device}", flush=True)
        print(f"Train samples: {train_samples}", flush=True)
        print(f"Batches per epoch: {train_batches}", flush=True)
        print(f"Batch size: {batch_size}", flush=True)
        print(f"Epochs: {getattr(self.args, 'pretrain_epochs', 'unknown')}", flush=True)
        print(f"Learning rate: {getattr(self.args, 'learning_rate', 'unknown')}", flush=True)
        print(f"Patience: {getattr(self.args, 'patience', 'unknown')}", flush=True)
        print(f"Multi-GPU: {getattr(self.args, 'use_multi_gpu', False)}", flush=True)
        print(f"Trainable parameters: {trainable_params:,}", flush=True)

        if hasattr(train_loader, "drop_last"):
            print(f"Drop last batch: {train_loader.drop_last}", flush=True)

        print("=" * 72, flush=True)
        return

    if batch_idx is not None:
        elapsed = time.time() - start_time if start_time is not None else None
        loss_text = f"{loss:.7f}" if loss is not None else "unknown"

        message = f"[Train] epoch={epoch}, batch={batch_idx}/{len(train_loader)}, loss={loss_text}"
        if elapsed is not None and elapsed > 0:
            speed = batch_idx / elapsed
            remaining = len(train_loader) - batch_idx
            eta_min = remaining / speed / 60 if speed > 0 else 0
            message += f", speed={speed:.2f} batch/s, ETA={eta_min:.1f} min"

        print(message, flush=True)