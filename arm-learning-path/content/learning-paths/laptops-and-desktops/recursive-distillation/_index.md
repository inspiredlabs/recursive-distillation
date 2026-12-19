---
title: Recursive Distillation Lowers Perplexity
description: Compare 3-bit and 4-bit Qwen3-VL models on Apple silicon using held-out text, photographs and documents. Decide which model to deploy.
minutes_to_complete: 90
who_is_this_for: Developers evaluating quantized vision-language models on Apple silicon.
learning_objectives:
  - Score the same image questions for two quantized models.
  - Train a successor using a teacher and a frozen copy of the previous student.
  - Check whether a text improvement carries over to image answers.
  - Decide which model to keep for your workload.
prerequisites:
  - Git and Python 3.11 or later to inspect the recorded answers.
  - An Apple silicon Mac with 16 GB of unified memory and 8 GB of free disk space for the training exercise.
  - Two separate collections of Markdown files for training and evaluation.
author: Scott Phillips
generate_summary_faq: false
rerun_summary: false
rerun_faqs: false
skilllevels: Advanced
subjects: AI/ML
armips: []
operatingsystems:
  - macOS
tools_software_languages:
  - Python
  - MLX
  - MLX LM
  - MLX-VLM
  - Hugging Face
further_reading:
  - resource:
      title: Recursive Distillation Lowers Perplexity (PDF)
      link: https://github.com/inspiredlabs/recursive-distillation/blob/main/recursive-distillation.pdf
      type: website
  - resource:
      title: Recursive distillation example and validation record
      link: https://github.com/inspiredlabs/recursive-distillation
      type: website
  - resource:
      title: MLX LM repository
      link: https://github.com/ml-explore/mlx-lm
      type: website
  - resource:
      title: Qwen3-VL-2B-Instruct-4bit model card
      link: https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit
      type: website
  - resource:
      title: Qwen3-VL-2B-Instruct-3bit model card
      link: https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-3bit
      type: website
weight: 1
layout: "learningpathall"
learning_path_main_page: "yes"
---

You want to save 205 MiB by switching from a 4-bit model to a 3-bit model. Both can read the year on a tax form. Can they also find the line for adjusted gross income?

Start with the recorded answers, then train a small adapter on an Apple silicon Mac. You'll see why a lower text perplexity can leave a document-reading error untouched and how to test for it before you switch models.

Read the [Recursive Distillation Lowers Perplexity (PDF)](https://github.com/inspiredlabs/recursive-distillation/blob/main/recursive-distillation.pdf) to compare the depth, language and control experiments and see how to test a model before release.
