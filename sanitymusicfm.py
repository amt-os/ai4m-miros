
def test_case_forward_enc_musicfm_dec_t5():
    import torch
    from model.ymt3_musicfm import YourMT3
    from config.config import audio_cfg, model_cfg, shared_cfg


    model_cfg["encoder_type"] = "musicfm"
    audio_cfg["codec"] = "melspec"
    audio_cfg["hop_length"] = 240
    audio_cfg["sample_rate"] = 24000
    audio_cfg["n_mels"] = 128
    audio_cfg["f_min"] = 0.0
    audio_cfg["f_max"] = None
    audio_cfg["input_frames"] = 720000


    model = YourMT3(audio_cfg=audio_cfg, model_cfg=model_cfg)
    model.eval()

    x = torch.randn(2, 1, 720000)
    #labels = torch.randint(0, 596, (2, 1024), requires_grad=False)

    output_length = int(1024 * 14.65)  # ≈ 15000 tokens for 30 seconds
    labels = torch.randint(0, 596, (2, output_length), requires_grad=False)

    # forward
    output = model.forward(x, labels)
    logits, loss = output['logits'], output['loss']  # logits: (2, 1024, 596) (B, N, vocab_size)

    # inference
    pred_ids = model.inference(x, None, 20)  # (2, 1, 20) (B, C, L)

test_case_forward_enc_musicfm_dec_t5()