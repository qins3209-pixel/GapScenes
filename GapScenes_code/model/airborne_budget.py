import time
import numpy as np
import torch
import common, fine_train, native_rgb
from settings import ck


def batch_schedule(n, samples, batch):
    rng = np.random.default_rng(common.SEED)
    orders = fine_train.window_batches(n, samples, rng)
    for _ in range(common.FINE_EPOCHS):
        order = next(orders)
        epoch = []
        for pos in range(0, len(order), batch):
            ids = order[pos : pos + batch]
            gain = rng.uniform(0.92, 1.08, size=len(ids)).astype(np.float32)
            bias = rng.uniform(-0.025, 0.025, size=len(ids)).astype(np.float32)
            epoch.append((ids, (gain, bias), int(rng.integers(4)), bool(rng.integers(2))))
        yield epoch


def train_group(names, data, meta, device, TRAIN):
    def weight(n):
        return ck(TRAIN, n)

    names = [n for n in names if not weight(n).exists()]
    if not names:
        return
    is_native = names == ["RGB"]
    batch = common.FINE_BATCH
    samples = min({"france": 120, "pooled": 360, "america": 240}[TRAIN], meta["windows"])
    weights = common.class_weights(meta["class_pixels"], device)
    stats = native_rgb.rgb_stats({"stats": meta}, device)
    models, opts, scalers, histories = {}, {}, {}, {}
    resume_file = weight(names[0]).parent / ("native_resume.pt" if is_native else "fine_resume.pt")
    saved = (
        torch.load(resume_file, map_location="cpu", weights_only=True)
        if resume_file.is_file()
        else {}
    )
    start = saved.get("epoch", 0)
    for n in names:
        common.reset_seed()
        model = native_rgb.NativeRGBUNet() if is_native else common.FineUNet(n)
        models[n] = model.to(device=device, memory_format=torch.channels_last)
        opts[n] = torch.optim.AdamW(
            models[n].parameters(), lr=common.LEARNING_RATE, weight_decay=1e-4
        )
        scalers[n] = torch.amp.GradScaler("cuda")
        histories[n] = []
        if saved:
            item = saved[n]
            models[n].load_state_dict(item["model"])
            opts[n].load_state_dict(item["optimizer"])
            scalers[n].load_state_dict(item["scaler"])
            histories[n] = item["loss"]
    schedule = batch_schedule(meta["windows"], samples, batch)
    clock = time.monotonic()
    print(
        "Starting",
        names,
        "training",
        samples,
        "windows/epoch, seed",
        common.SEED,
        "resume epoch",
        start,
        flush=True,
    )
    for epoch, batches in enumerate(schedule, 1):
        if epoch <= start:
            continue
        losses = {n: [] for n in names}
        for ids, aug, rot, flip in batches:
            channels = data["rgb"][ids]
            valid = np.unpackbits(data["valid"][ids], axis=-1) != 0
            if is_native:
                rgb = native_rgb.normalize(channels, valid, stats, device, aug)
                targets = data["y_native"][ids]
            else:
                rgb, chm = fine_train.normalize(
                    channels, valid, data["chm"][ids], meta, device, aug
                )
                chm = common.transform(chm, rot, flip)
                targets = data["y"][ids]
            rgb = common.transform(rgb, rot, flip)
            y = common.transform(
                torch.as_tensor(targets, device=device, dtype=torch.long), rot, flip
            )
            for n in names:
                opts[n].zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = models[n](rgb) if is_native else models[n](rgb, chm)
                    loss = common.objective(logits, y, weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite {n} loss in epoch {epoch}")
                scalers[n].scale(loss).backward()
                scalers[n].step(opts[n])
                scalers[n].update()
                losses[n].append(loss.detach())
                del logits, loss
        for n in names:
            histories[n].append(dict(epoch=epoch, loss=float(torch.stack(losses[n]).mean())))
        checkpoint = {
            n: dict(
                model=models[n].state_dict(),
                optimizer=opts[n].state_dict(),
                scaler=scalers[n].state_dict(),
                loss=histories[n],
            )
            for n in names
        }
        checkpoint["epoch"] = epoch
        tmp = resume_file.with_suffix(".partial")
        torch.save(checkpoint, tmp)
        tmp.replace(resume_file)
        print(
            "Epoch",
            epoch,
            "/",
            common.FINE_EPOCHS,
            {n: round(histories[n][-1]["loss"], 5) for n in names},
            "seconds",
            round(time.monotonic() - clock),
            flush=True,
        )
    for n in names:
        details = dict(
            stats=meta,
            seed=common.SEED,
            epochs=common.FINE_EPOCHS,
            samples_per_epoch=samples,
            batch=batch,
            class_weights=weights.cpu().tolist(),
            training_grid_m=0.1 if is_native else 1,
            train_windows_m=96,
            history=histories[n],
            decision="argmax",
        )
        common.save_model(TRAIN, "RGB_0p1m" if is_native else n, models[n], details)
        print("Saved final checkpoint", n, flush=True)
    resume_file.unlink(missing_ok=True)
