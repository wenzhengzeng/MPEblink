<h1 align="center"><img src="pictures/eye_icon.svg" height="38" align="absmiddle" alt=""> MPEblink: Multi-Person Eyeblink Detection in the Wild</h1>
<p align="center">Official datasets, models, and code for <b>InstBlink</b> (CVPR 2023) and its extension <b>InstBlink++</b></p>
<p align="center"><img src="pictures/demo1.gif" width="50%"/><img src="pictures/demo2.gif" width="50%"/></p>

<div align="center">
<h3>🔥 InstBlink++: Real-Time Multi-Person Eyeblink Detection in Untrimmed In-the-Wild Videos</h3>
<p><a href="https://wenzhengzeng.github.io/">Wenzheng Zeng</a><sup>1,2</sup>,
Xintao Zhang<sup>1&#42;</sup>,
Jinfang Gan<sup>1&#42;</sup>,
<a href="https://scholar.google.com/citations?user=NeKBuXEAAAAJ">Yang Xiao</a><sup>1‡</sup>,
Yang Wang<sup>1</sup>,
Yuanbo Lian<sup>1</sup>,
<a href="https://scholar.google.com/citations?user=396o2BAAAAAJ">Zhiguo Cao</a><sup>1</sup>,
<br>
<a href="https://scholar.google.com/citations?user=UX5N_FQAAAAJ">Zhiwen Fang</a><sup>3</sup>,
<a href="https://scholar.google.com/citations?user=No9OsocAAAAJ">Difei Gao</a><sup>2</sup>,
<a href="https://joeyzhouty.github.io/">Joey Tianyi Zhou</a><sup>4</sup>,
<a href="https://cse.buffalo.edu/~jsyuan/">Junsong Yuan</a><sup>5</sup></p>
<p><sub><sup>1</sup>Huazhong University of Science and Technology, <sup>2</sup>National University of Singapore,<br><sup>3</sup>Southern Medical University, <sup>4</sup>A&#42;STAR, <sup>5</sup>University at Buffalo<br><sup>&#42;</sup>Core contributors and co-second authors &nbsp; <sup>‡</sup>Corresponding author</sub></p>
<p><a href="docs/InstBlinkPP.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTUgMWgxMGw1IDV2MTdINXpNMTQgM3Y0aDR6TTggMTF2Mmg5di0yek04IDE1djJoOXYtMnoiIGZpbGwtcnVsZT0iZXZlbm9kZCIvPjwvc3ZnPg%3D%3D" alt="Paper"></a>
<a href="https://huggingface.co/datasets/Tao-HUST/MPEblink2.0"><img src="https://img.shields.io/badge/Dataset-MPEblink_2.0-1f6feb?logo=huggingface" alt="MPEblink 2.0 dataset"></a>
<a href="https://huggingface.co/wenzhengzeng/InstBlinkPP"><img src="https://img.shields.io/badge/Model-InstBlinkPP-e8710a?logo=huggingface" alt="Model"></a>
<a href="#-instblink-training--inference-1"><img src="https://img.shields.io/badge/Code-Training_%26_Inference-2ea44f?logo=github&logoColor=white" alt="Code"></a></p>
</div>

<hr>

<div align="center">
<h3>InstBlink: Real-time Multi-person Eyeblink Detection in the Wild for Untrimmed Video</h3>
<p><b>CVPR 2023</b></p>
<p><a href="https://wenzhengzeng.github.io/">Wenzheng Zeng</a><sup>1</sup>,
<a href="https://scholar.google.com/citations?user=NeKBuXEAAAAJ">Yang Xiao</a><sup>1</sup>,
Sicheng Wei<sup>1</sup>,
Jinfang Gan<sup>1</sup>,
Xintao Zhang<sup>1</sup>,
<a href="https://scholar.google.com/citations?user=396o2BAAAAAJ">Zhiguo Cao</a><sup>1</sup>,
<br>
<a href="https://scholar.google.com/citations?user=UX5N_FQAAAAJ">Zhiwen Fang</a><sup>2</sup>,
<a href="https://joeyzhouty.github.io/">Joey Tianyi Zhou</a><sup>3</sup></p>
<p><sub><sup>1</sup>Huazhong University of Science and Technology, <sup>2</sup>Southern Medical University, <sup>3</sup>A&#42;STAR</sub></p>
<p><a href="https://arxiv.org/abs/2303.16053"><img src="https://img.shields.io/badge/arXiv-2303.16053-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://wenzhengzeng.github.io/mpeblink/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTEyIDJsMTAgOWgtM3YxMGgtNXYtNmgtNHY2SDVWMTFIMnoiLz48L3N2Zz4%3D" alt="Project Page"></a>
<a href="https://www.youtube.com/watch?v=ngME7dym0Uk"><img src="https://img.shields.io/badge/Video-YouTube-red?logo=youtube&logoColor=white" alt="Video"></a>
<a href="https://wenzhengzeng.github.io/mpeblink/static/images/cvpr23_poster.pdf"><img src="https://img.shields.io/badge/Poster-PDF-8a63d2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTIgM2gyMHYxOEgyek00IDV2MTJsNS02IDQgNSAzLTMgNCA0VjV6IiBmaWxsLXJ1bGU9ImV2ZW5vZGQiLz48L3N2Zz4%3D" alt="Poster"></a>
<a href="https://zenodo.org/record/7754768"><img src="https://img.shields.io/badge/Dataset-MPEblink_1.0-1f6feb?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTEyIDFjNSAwIDkgMS42IDkgMy43UzE3IDguNDAwIDEyIDguNDAwIDMgNi44MDAgMyA0LjcwMCA3IDEgMTIgMXpNMyA3LjUwMGMyIDEuNTAwIDUgMi4yMDAgOSAyLjIwMHM3LS43IDktMi4yMDB2NWMwIDItNCAzLjYwMC05IDMuNjAwcy05LTEuNjAwLTktMy42MDB6TTMgMTUuMzAwYzIgMS41MDAgNSAyLjIwMCA5IDIuMjAwczctLjcgOS0yLjIwMHY0YzAgMi00IDMuNzAwLTkgMy43MDBzLTktMS43MDAtOS0zLjcwMHoiLz48L3N2Zz4%3D" alt="MPEblink 1.0 dataset"></a>
<a href="#-demo"><img src="https://img.shields.io/badge/Demo-Run-e8710a?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTUgMmwxNiAxMEw1IDIyeiIvPjwvc3ZnPg%3D%3D" alt="Demo"></a></p>
</div>

## 📢 News

- **[2026.4]** We release [MPEblink2.0](#mpeblink2-update) and [InstBlink++](#instblinkpp-update), check out our [extended report](https://github.com/wenzhengzeng/MPEblink/blob/main/docs/InstBlinkPP.pdf) for details. Besides, also check out our new work [DeFB](https://github.com/jinfanggan/DeFB), featured with higher eyeblink detection performance and easy-to-use environment (without MMCV dependency).
- **[2023.6]** We release MPEblink and Instblink.
- **[2023.2]** Our work is accepted by CVPR 2023. 


## 🔆 Highlights 

- **New Task:** It is the first time that the task of instance-level multi-person eyeblink detection in untrimmed videos is formally defined and explored. We think that a good multi-person eyeblink detection algorithm should be able to (1) detect and track human instances’ faces reliably to ensure the instance-level analysis ability along the whole video, and (2) detect eyeblink boundaries accurately within each human instance to ensure the precise awareness of their eyeblink behaviors. We design new metrics to give attention to both instance awareness quality and eyeblink detection quality;
- **New Dataset:** To support this research task, we introduce  [MPEblink 1.0](https://doi.org/10.5281/zenodo.7754768) & [MPEblink2.0](https://huggingface.co/datasets/Tao-HUST/MPEblink2.0). It is featured with multi-instance, unconstrained, and untrimmed, which makes it more challenging and offers a closer correspondence to real-world demands; 
- **New Framework:** We propose a one-stage multi-person eyeblink detection method InstBlink. It can jointly perform face detection, tracking, and instance-level eyeblink detection. Such a task-joint paradigm can benefit the sub-tasks uniformly. Benefited from the one-stage design, InstBlink also shows high efficiency especially in multi-instance scenarios.
- **Open Source:** We release the dataset, model, and code for training, testing, and demo, aiming to foster progress in relevant research fields.
- <a id="mpeblink2-update"></a>🔥 **Dataset Latest Update:** We upgrade MPEblink 1.0 to MPEblink 2.0 by providing higher-quality annotations, expanding scenario diversity with a particular emphasis on dense and long-video settings, and introducing an enhanced evaluation metric, IB, as a unified metric that mitigates the bias of the two standalone metrics used in the conference version. 
- <a id="instblinkpp-update"></a>🔥 **Model Latest Update:** We propose InstBlink++ with disentangled fine-grained eye modeling and global–local feature interaction, achieving substantial
performance gains while preserving the real-time advantages, which significant performance improvements on both instance localization and eyeblink detection.

<!-- <div align="center">
<img src="pictures/fig1.png" width="75%"/>
</div> -->

## 🚀 Implementation of InstBlink
<!-- <div align="center">
<img src="pictures/instblink.png" width="80%"/>
</div> -->
<!-- InstBlink is a one-stage multi-person eyeblink detection framework that can jointly perform face detection, face tracking, and instance-level eyeblink detection. -->

### Installation

1. Create a new conda environment:

   ```bash
   conda create -n instblink python=3.9
   conda activate instblink
   ```
   
2. Install Pytorch (1.7.1 is recommended), scipy, tqdm, pandas.

3. Install MMDetection. 

   * Install [MMCV](https://mmcv.readthedocs.io/en/latest/get_started/installation.html) first. 1.4.8 is recommended.

   * ```bash
     cd MPEblink
     pip install -v -e .
     ```

### Data Preparation

1. Download [MPEblink 1.0](https://doi.org/10.5281/zenodo.7754768) and [MPEblink2.0](https://huggingface.co/datasets/Tao-HUST/MPEblink2.0). Set `MPEBLINK2_ROOT` for InstBlink++, or update the corresponding dataset config for InstBlink.

2. Convert the videos to raw frames.
    ```bash
    python tools/dataset_converters/mpeblink_build_raw_frames_dataset.py --root $YOUR_DATA_PATH
    ```

### ⭐ Demo

You can put some videos in `demo_video/source_video/` and get the visualization inference result in `demo_video/visual_result/` by running the following command:

  ```bash
  bash tools/code_for_demo/demo.sh
  ```


## 🚀 Instblink Training & Inference 

#### Inference & Evaluation

* You can download the pre-trained model at [Google Drive](https://drive.google.com/file/d/1kRx_pPpOwAk9D6O3M5Ed7vyAqkZbCh83/view?usp=sharing) or [Baidu Drive (code avk9)](https://pan.baidu.com/s/1UxZ7PDc76wc5y3n5QUqFqg) and put it in the `pretrained_models` directory.

* Run `test.sh` for inference and evaluation. Remember to change the dataset path into yours.

  ```bash
  bash tools/test_eval.sh
  ```


#### Training

* Download the pretrained [tevit_r50](https://github.com/hustvl/Storage/releases/download/v1.1.0/tevit_r50.pth) model and place it in the `pretrained_models` directory.

* Run `train.sh` to begin training.

  ```bash
  bash tools/train.sh
  ```

## 🚀 Instblink++ Training & Inference 

#### Inference & Evaluation

* You can download the pre-trained model at [Hugging Face](https://huggingface.co/wenzhengzeng/InstBlinkPP) or [Quark Drive](https://pan.quark.cn/s/0caf047816e2) and put it in the `pretrained_models` directory.

* Set the annotation and raw-frame paths, then run `test_eval_instblink_plus.sh`.

  ```bash
  JSON=/path/to/annotations/test.json \
  ROOT=/path/to/test_rawframes/ \
  bash tools/test_eval_instblink_plus.sh
  ```

#### Evaluation metrics

To evaluate an existing converted prediction file without running inference:

```bash
python tools/eval_mpeblink.py --json /path/to/test.json --results /path/to/converted.json
```

The evaluator prints Inst-AP and Blink-AP as before, and now also reports
IB, IB50 and IB75 as fractions between 0 and 1. For each Blink-AP variant,
`IB = Blink-AP * TP / (TP + 0.5 * FP + 0.5 * FN + 1e-6)`.
TP and FP count predicted instances matched and unmatched respectively;
FN counts **unmatched ground-truth instances**. The instance matching uses
spatiotemporal face-box IoU 0.5, the all-area range and at most 100 detections
per video. Blink-AP is calculated on matched instances across temporal IoU
thresholds 0.50:0.05:0.95; IB50 and IB75 use the corresponding temporal AP.
The instance IoU threshold is separate from any detector confidence or blink
event extraction thresholds configured during inference/conversion. If no
Blink-AP is defined, IB is reported as zero. Existing inference and prediction
files do not need to be regenerated to recompute these metrics.

#### Training

* Download the pretrained [tevit_r50](https://github.com/hustvl/Storage/releases/download/v1.1.0/tevit_r50.pth) model and place it in the `pretrained_models` directory.

* Set the MPEblink2 root and run `train_instblink_plus.sh`.

  ```bash
  MPEBLINK2_ROOT=/path/to/MPEblink2/ bash tools/train_instblink_plus.sh
  ```

## ❤️ Acknowledgement

This code is inspired by [TeViT](https://github.com/hustvl/TeViT) and [MMDetection](https://github.com/open-mmlab/mmdetection). Thanks for their great contributions on the computer vision community.

## 🎓 Citation

If you find our work useful in your research, please consider to cite our paper:

  ```
  @inproceedings{zeng2023real,
    title={Real-time Multi-person Eyeblink Detection in the Wild for Untrimmed Video},
    author={Zeng, Wenzheng and Xiao, Yang and Wei, Sicheng and Gan, Jinfang and Zhang, Xintao and Cao, Zhiguo and Fang, Zhiwen and Zhou, Joey Tianyi},
    booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    pages={13854--13863},
    year={2023}
  }
  ```



