import soundfile as sf


def load_audio(path, sample_rate):
    waveform, original_rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)

    if original_rate != sample_rate:
        import torch
        import torchaudio

        waveform = torchaudio.functional.resample(torch.from_numpy(waveform), original_rate, sample_rate).numpy()
    return waveform
