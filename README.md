# Team 3 · EEG classification and description retrieval

[Training notebook](final_project.ipynb) · Hanlei Wu, 11-685.
The notebook contains the training loops used for the report, reconstructed from the original Python runs. The modules supply the FC, CNN and linear models, retrieval, conditional diffusion and evaluation. GitHub's code view can open the notebook directly.

### Run

Use Python 3.12 and the CUDA-enabled PyTorch 2.11 build for your GPU, install the remaining packages with `python -m pip install -r requirements.txt`, and start Jupyter in this folder. Use a fresh checkout for independent runs. Epochs, seeds, device choices, checkpoints and validation criteria are set in the training cells. The complete pipeline uses both CPU and CUDA. Run the course cells in order; paper replication has its own input requirements.

### Prepared inputs

- **Classification and diffusion**: supply `cache/{train,validation,test}_{x,y,subjects}.npy`. Arrays are float32 EEG `[N,61000]` (time then electrode), int64 object labels 0–19, and original integer participant IDs. For participants 02,03,05,09,14,15,17,19,20,23,24,28,29, stack the low-speed 1000 Hz trials in participant/session/run/trial order. Split sessions 1–3 / 4 / 5. At each time/channel fit the training mean, subtract it, clip to ±500 µV, then standardize using the clipped training mean and standard deviation (minimum 1e−6). Use these training statistics on all splits.
- **Retrieval**: supply the release's `captions.txt` and images in `final_tasks/course_assets/` (images under `images/`), and a `final_tasks/trial_images.csv` in matching array order with columns `split,subject,label,category,image_name`. Use the per-run image CSV in the release to join trial index to stimulus filename. Subject IDs in this CSV have the form `sub-02`; filenames use the course image stems (strip the stimulus suffix `_resized`). Candidate descriptions use the `abstracted` field. The model verifies trial labels and subject order.
- **Pretrained weights**: supply Hugging Face [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) and [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) snapshots at `final_tasks/model_assets/clip-vit-base-patch32/` and `final_tasks/model_assets/roberta-base/`.
- **Table 7 replication**: set `EEG_TABLE7_DATA` to the full low-speed [OpenNeuro dataset](https://openneuro.org/datasets/ds005589/versions/1.0.3) (400 EEG arrays and their labels), and `EEG_TABLE7_CODE` to the [authors' technical_validate folder](https://github.com/xuesn/EEGDataset/tree/b8d85cfd22d8922273de4c094b9829aa1252ed8f/technical_validate). The notebook trains with the original dataset loader, model and train function and reports the paper's maximum-over-epochs score separately from the course test score.

[Course data release](https://huggingface.co/datasets/nayeshag/11785-gp-eeg/tree/6d069c3d5dfb0b03979ca66c9d4975a0fce7b0c1) · [Dataset paper](https://doi.org/10.1038/s41597-025-04843-x)
