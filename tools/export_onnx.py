import gigaam

model = gigaam.load_model("v4_rnnt", device="cpu", download_root="/models")
stream = gigaam.GigaAMStreaming(model, language="ru")
stream.set_future_context_ms(160)
stream.to_onnx(dir_path="/onnx")
