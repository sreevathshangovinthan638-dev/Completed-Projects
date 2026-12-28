# Release review

**Private development only. Public release is pending.**

- [x] Existing owner, remote, default branch, private status and push access checked through the authenticated GitHub API.
- [x] Local rules exclude images, patient tables, credentials, reports, caches, environments, checkpoints and papers.
- [x] Source references replace redistributed research papers. No downloadable training data are included.
- [x] [PAD](https://data.mendeley.com/datasets/zr7vgbcyr2/1) lists CC BY 4.0. [HAM archive](https://api.isic-archive.com/collections/212/) describes noncommercial attribution terms. Review each [ISIC challenge release](https://challenge.isic-archive.com/data/) individually.
- [x] [Torchvision](https://github.com/pytorch/vision) lists BSD-3-Clause for code. The [ViT model card](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k) lists Apache-2.0. No weights or third-party datasets are redistributed.
- [x] Exclude the binary collection and derived weights from this code release. Their redistribution rights remain unresolved.
- [x] GitHub detected the Apache-2.0 license at the repository root.
- [x] Owner selected [Apache-2.0](LICENSE) for original code. External assets are excluded.
- [x] Reviewed original history and staged files for private records, credential patterns, large files and saved notebook outputs. Verified the master file hashes on GitHub.
- [ ] Confirm the right to publish all original and inherited code under these terms.
- [x] Keep the author name and omit the student identifier from release files.
- [ ] Obtain explicit final approval to change repository visibility.
- [ ] Verify anonymous access after an approved visibility change.

Review history again before any visibility change. Secret pattern checks are best effort. A private repository is not a place to store patient data.
