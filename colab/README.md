# Colab inference and comparison

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simple-happy-802/vEMDestripe/blob/main/colab/vEMDestripe_Bumbarger_Pipeline_Demo.ipynb)

Select **Runtime → Run all**. CPU and GPU runtimes both run the released E1 block32 network. The notebook verifies the v3 asset checksums and adds 32 adjacent original sections to the 32-section comparison window. See [data attribution](DATA_LICENSE.md).

1. Inspect the 16 spatially screened reference sections on a common grey scale. The printed filenames map the stack offsets to Bumbarger13 section numbers.
2. Run E1 and σ16 photometric calibration on local sections 761–824 inclusive. The processing receipt verifies that inference used the displayed references. The calibration target is the original 64-section input.
3. View matched original and calibrated XZ and YZ sections. Change X or Y in the display cell to inspect another location. Both images share the same 0–255 window and physical Z resampling.
4. Inspect the original input, live output and saved EMISAC, FECNet and SSCOR outputs on their shared window (777–808). The ZIP includes the calibrated images, selected references, coordinates, processing records, metrics and comparison provenance.

In step 2, `BATCH_SIZE = 'auto'` selects a batch size using available CUDA memory and processes one section at a time on CPU. To request a fixed size, set a positive integer such as `BATCH_SIZE = 4` before **Run all**. If a CUDA batch runs out of memory, inference retries with a smaller batch down to one section. The notebook prints the requested, initial and effective sizes and the retry count, also recorded in `E1_sigma16/processing.json`. Selection and σ16 calibration still use all 64 sections together. To change the setting after a run, rerun the notebook from the first cell to create a fresh results folder.

The five-way evaluation uses native-Z ASID and axis-specific kidney-reference NIQE. See the [metric protocol](NIQE_PROTOCOL.md) and [comparison provenance](THIRD_PARTY_METHODS.md). Both selection and calibration are specific to the 64-section demonstration. The [previous full-volume-output replay](https://github.com/simple-happy-802/vEMDestripe/blob/45af17288f5a00a02f051bf2047e8703a6eed116/colab/vEMDestripe_Bumbarger_Pipeline_Demo.ipynb) remains available.

### CPU demonstration output

[View the 16 reference sections](previews/reference_sections.png)

![Original and calibrated Bumbarger13 sections at Y = 512 and X = 512](previews/matched_XZ_YZ.png)
