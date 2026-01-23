# ImplementingTransformers

Welcome to the Implementing Transformers Practical Course.

## Session Times

The sessions are designated for questions concerning implementations and the current practical (the course is a practical course there will be no "lectures").

Monday: 16:30-18:00 (Gebäude 25.22 / U1.52)

Wednesday: 16:30-18:00 (Gebäude 25.12 / 01.51)

## Contact details

Join the Rocket Chat group: https://rocketchat.hhu.de/channel/Implementing-Transformer-Models

Email: cvanniekerk@hhu.de / linh@hhu.de

## Schedule

| Week | Dates         | Practical                                                                   | Evaluation |
| ---- | ------------- | --------------------------------------------------------------------------- | ---------- |
| 1    | 13-17.10.2025 | Practical 1: Getting Started and Introduction to Transformers and Attention |            |
| 2    | 20-24.10.2025 | Practical 2: Introduction to Unit Tests and Masked Attention                |            |
| 3    | 27-31.10.2025 | Practical 3: Tokenization                                                   | Test 1     |
| 4    | 3-7.11.2025   | Practical 4: Data Preparation and Embedding Layers                          |            |
| 5    | 10-14.11.2025 | Practical 5: Multi-Head Attention and Transformer Encoder                   |            |
| 6    | 17-21.11.2025 | Practical 6: Transformer Encoder and Decoder Layers                         |            |
| 7    | 24-28.11.2025 | Practical 6: Transformer Encoder and Decoder Layers                         | Test 2     |
| 8    | 1-5.12.2025   | Practical 7: Complete Transformer Model                                     |            |
| 9    | 8-12.12.2025  | Practical 8: Training and Learning rate Schedules                           |            |
| 10   | 15-19.12.2025 | Practical 9: Training the model                                             | Test 3     |
| 11   | 5-9.01.2026   | Practical 9: Training the model                                             |            |
| 12   | 12-16.01.2026 | Practical 10: Autoregressive Generation and Evaluation                      |            |
| 13   | 19-23.01.2026 | Practical 11: GPU Training (Colab)                                          |            |
| 14   | 26-30.01.2026 |                                                                             | Test 4     |

## Evaluation

The evaluation for this course will be based on two components: class tests and a final project.

### Class Tests

Throughout the semester, there will be a total of four class tests. These tests are designed to assess your understanding of the key concepts and practical exercises covered in the course. Each test will focus on specific topics covered up to that point in the course.

**Eligibility for Final Project:** In order to be eligible to submit the final project, students must achieve an average of 50% across the four tests.

### Final Project

The final project consists of both a written report and an oral presentation. This project is your opportunity to showcase the depth of your understanding and ability to apply the concepts learned throughout the course.

Report Guidelines:

**Word Limit:** The report should not exceed 2500 words.

**Page Limit:** The report must be a maximum of 8 pages.

**Content:**
Your report should be comprehensive yet concise, ensuring that it is self-contained and covers all necessary topics.
A brief introduction is recommended, providing an overview of the transformer model and laying the groundwork for the report.
The report must include experimental results and responses to the questions from the practical sheets. When incorporating responses, ensure they are seamlessly integrated into the narrative rather than being presented in a Q&A format.
Conclude the report with a summary that encapsulates the main findings and insights gained from the practicals.

Structure: While your report may follow the structure of a standard research paper, it is important that your content and perspective are original. It must not simply replicate the "Attention Is All You Need" paper, but instead should provide your unique insights and understanding based on the course work.

Word Count: Please include the word count at the end of your report. Note that equations are exempt from the word count.

Code Submission: Your code should be submitted along with your report. You may either:
Include a link to your Git repository (make sure to grant me access), or
Submit a compressed copy of your code files.

Note: To achieve a distinction final grade, your report should not only illustrate an understanding of the course material but also demonstrate originality and creativity. To do so it is required to include a extra small-scale experiments and analysis of some variation to the transformer model, the task, the training setup etc. Find below a list of potential project topics to inspire you.

**Potential Project Topics:**

-   Optimising Inference: Grouped Query Attention (GQA)
    Instead of a simple comparison, this project should focus on the specific trade-off GQA solves: balancing the quality of Multi-Head Attention with the speed of Multi-Query Attention.
    -   Implementation: Build a GQA module and compare it against a baseline Multi-Head Attention (MHA) implementation.
    -   Analysis: Investigate the trade-offs between memory bandwidth usage and model perplexity. Does GQA maintain accuracy while significantly reducing key-value (KV) cache size?
    -   Experimentation: Run synthetic experiments to measure the speedup in decoding latency on varying batch sizes.
-   Gated Attention Mechanisms: This project moves beyond standard attention to explore how gated attention mechanisms control information flow.
    -   Implementation: Replace standard attention mechanisms with gated attention mechanisms.
    -   Analysis: Evaluate the stability of convergence. Does the gating mechanism allow the model to ignore irrelevant tokens more effectively than standard dot-product attention?
    -   Experimentation: Use synthetic tasks (such as the copy task or associative recall) to demonstrate if gated architectures converge faster or achieve lower loss.
-   Relative Positioning: Rotary Positional Embeddings (RoPE): This project focuses on modern positional encoding techniques that are crucial for LLaMA and other state-of-the-art models.
    -   Implementation: Implement RoPE by rotating the query and key vectors in the embedding space, contrasting this with standard additive sinusoidal embeddings.
    -   Analysis: Discuss the mathematical properties of RoPE, specifically its translation invariance and how it encodes relative distances via rotation matrices.
    -   Experimentation: Test the model's ability to extrapolate to sequence lengths longer than those seen during training (length generalisation).
-   GPU Training: Explore the advantages and challenges of training transformer models on GPUs.
    -   Implementation: Set up the transformer model to train on both CPU and GPU environments.
    -   Analysis: Discuss the differences in architecture between CPUs and GPUs that impact training efficiency.

**Presentation Guidelines:**
Prepare a 10-minute presentation highlighting the most important aspects of your report.
The presentation should focus on key insights, challenges, and outcomes from your project.

**Submission Deadlines.**

-   Report: 06.02.2025
-   Presentation dates: 16-18.02.2025

**Submission:**

-   Remember to send your code together with your report. You can either add a link to your git repo (remember to grant me access) or a copy of your code (compressed).
-   Please send your final report to: cvanniekerk@hhu.de with the subject "Implementing Transformer Model Final Handin"

Good luck, and I look forward to seeing the results of your hard work!
