# SMS 2DPC Acquisition and Reconstruction
Author: Tarun Naren

Details on acquiring SMS 2DPC images with the PCVIPR sequence. Work was originally started by Grant Roberts and continued by me.

## Background
### Acquisition
In the preliminary version of this SMS sequence, the number of acquired slices (SMS factor), $N_s$, and slice separation distance, $d_s$, were hard coded to values of 2 and 156 mm. The sequence was then updated to allow for acquiring an arbitrary $N_s$ and $d_s$, defined through the use of research control variables. The location of excited slices were arranged evenly around isocenter parallel to the z-axis according to 

$Z(n) = n\cdot d_s - \frac{d_s}{2(N_s - 1)}$

for $n \in \{0, 1, \dots, N_s - 1\}$

where $Z(n)$ is the location of slice $n$ in mm relative to isocenter. Radial CAIPI phase blipping as described by Setsompop et al. [1] was implemented with the slice-specific phase blips $\phi_n$ constructed according to 

$\phi_n = \frac{2n-N_s+1}{N_s}\pi$

and applied to every $n^{th}$ projection to induce the desired phase cycling patterns. A multi-band radiofrequency excitation (RF) pulse was constructed by summing $N_s$ complex-valued excitation bands with the slice-specific phase blips $\phi_n$ as described by

$RF(t) = A(t) \sum_{n=0}^{N_s-1} e^{i(\Delta \omega_n + \phi_n)} $

where $A(t)$ is a complex RF waveform and $\Delta \omega_n$ is the frequency of excited slice $n$. 

### Reconstruction
The original reconstruction framework used for this SMS sequence utilized a standard parallel imaging based reconstruction (PILS) with slices solved for independently by applying the conjugate of the CAIPI phase blip pattern during reconstruction. To improve upon this and enable constrained reconstructions for highly undersampled acquisitions, an iterative conjugate-gradient SENSE (CG-SENSE) reconstruction was implemented. This reconstruction framework was modified according to Yutzy et al. [2] to simultaneously solve for all slices in each iteration. This inverse problem is described by 

$\min_x \frac{1}{2} \lVert DCFSx - y \rVert_2^2 + \frac{\lambda}{2}\left\Vert x \right\Vert_2^2 $

where $D$ is the density compensation factor, $C$ are the conjugate phase blips for each slice, $F$ is the nonuniform Fourier transform, $S$ are multichannel coil sensitivity maps, $x$ is the estimated image, $y$ is the acquired k-space data, and $\lambda$ is the regularization parameter.

[1] K. Setsompop, B. A. Gagoski, J. R. Polimeni, T. Witzel, V. J. Wedeen, and
L. L. Wald, “Blipped-Controlled Aliasing in Parallel Imaging (blipped-CAIPI) for
simultaneous multi-slice EPI with reduced g-factor penalty,” Magnetic Resonance
in Medicine, vol. 67, no. 5, pp. 1210–1224, May 2012, issn: 0740-3194. doi:
10.1002/mrm.23097 PMID: 21858868. 

[2] S. R. Yutzy, N. Seiberlich, J. L. Duerk, and M. A. Griswold, “Improvements in multi-
slice parallel imaging using radial CAIPIRINHA,” Magnetic Resonance in Medicine,
vol. 65, no. 6, pp. 1630–1637, Jun. 2011, issn: 1522-2594. doi: 10.1002/mrm.22752
PMID: 21287592.

## Pulse Sequence 
The SMS pulse sequence is currently implemented as a modification of the main PCVIPR PSD and is stored in the `sms_2d` branch of the ViprGit repository. This code is currently not stored on GitHub due to containing proprietary GE code so the remote repository I pulled from is stored on the Radiology network at `CVMRIGroup/Software/PSD/ViprGit`. A copy of the local repository with the working `sms_2d` branch is currently located right next to it at `CVMRIGroup/Software/PSD/ViprGit_SMS`.

PSD compilation follows the same process as compiling the regular PCVIPR sequence. For more details on the exact implementation and changes made, check the git commit history.  As of the writing of this document, the sequence was last recompiled for MR 30.1 R_04.

The SMS sequence has been saved on both WIMR 1 and 2 in the folder `/usr/g/M/naren_sms`. Additionally, there is an autorecon script set up with the code `9426` which will automatically copy the data to the radiology network and run a preliminary recon (`19426` is the same but sends to the ADRC folder). The latest protocol containing this sequence is named `Naren_SMS_PWV_20260201`. 

### Sequence Prescription
Prescribing this sequence is kind of complicated and requires some extra time and math at the scanner. This is because the PCVIPR seqeuence's 2D mode is currently broken and I couldn't work out exactly why. As a workaround, the SMS sequence is coded as a 3D acquisition rather than a 2D multi-slice acquisition and therefore prescribes as a 3D volume (the single slice 2D acquisition also has the same issue). This leads to a complication, namely **the visual prescription via the scanner GUI does not match the actual prescription of the imaging planes**. However, I have also created workaround for this. To explain everything, here is a walkthrough to setting up this sequence from scratch and prescribing it (skip to step 4 if you're pulling this from an existing protocol).

#### Setting up the sequence

1. Pull a random pulse sequence (a localizer for example) and add it to your protocol
2. Click imaging options and set 
    - Plane: Axial
    - Mode: 3D
    - Family: Vascular
    - Pulse: Phase Contrast
    - PSD Name: `/usr/g/M/naren_sms/pcvipr` (or whatever folder you've put the SMS psd files in)
    
    You might need to copy and paste the sequence to force it to reload after adjusting this
3. Now the sequence is set to PCVIPR. Under the Advanced tab you will need to set a couple of control variables to set up the SMS acquisition. 
    - CV0: 28 (sequence mode, should read SMS 2DPC)
    - CV5: 9426 (if you're using the autorecon script I wrote, else just 9412 to do the usual data copying)
    - CV6: 1 (enables the internal 2D flag)
    - CV11: 9 (golden angle sampling)
    - CV14: 1 (turns on 2D radial trajectory)
    - CV17: number of radial projections
    - CV28: SMS factor (number of slices you want to acquire)
    - CV29: SMS FOV in mm (this is the total FOV in the z direction, i.e., SMS FOV = SMS Factor $\times$ spacing between slices)
    
    You might need to copy and paste the seqeunce again to force it to reload after setting CV0.

4. Set the remaining imaging variables such as FOV, bandwidth, VENC, etc.

#### Prescribing the sequence 
1. For the prescription of the SMS sequence, it is important to note that the slices are prescribed around the center of the displayed volume, but the height of the prescription volume does not actually affect the SMS FOV. The SMS FOV is instead controlled solely by CV29. The height of the prescription volume is controlled by the slice thickness and slices per slab options but this only affects the visual appearance of the prescription volume. Therefore, the least confusing way to prescribe the sequence is to match the visual GUI with the values specified by CV28 and CV29.

2. To match the GUI with the actual prescription volume, use this formula to calculate the required height of the prescription volume
    - Volume height = SMS FOV $\times\frac{(\text{SMS Factor} - 1)}{\text{SMS Factor}}$

    and then use the slice thickness and slices per slab options to match this value. For simplicity, I kept the slice thickness at 2 mm and just manipulated the number of slices per slab. Slices per slab can only be an even number so in the case where the volume height did not evenly divide, I rounded up to the nearest possible number.

    - Ex: If SMS factor = 3 and SMS FOV = 300, then volume height = 200. With slice thickness = 2 mm, the number of slices should then be set to 100. Then the prescription UI will match such that the top slice will be acquired at the top of the volume and the bottom slice at bottom of the volume.

![sms prescription](prescription.png)
*A. Example of misleading prescription for SMS factor 3 where F = SMS FOV, S = spacing between slices, and V = Volume height. The center slice will be prescribed at the center of V but the top and bottom slices do not match where the actual slices will be prescribed according to the SMS factor and SMS FOV.*

*B. Example of adjusted prescription. The height of V is adjusted via the slice thickness and slices per slab options which do not affect the actual SMS slice locations but do adjust V to visually match what is being prescribed.*

3. This is fairly cumbersome to do on the spot at the scanner so I wrote a Python script to do this calculation for me. The script is located in `sms_utils.py` and takes in 
    - the SMS factor
    - the desired locations of the top and bottom slices (according to the S/I values listed under Start and End where S is positive and I is negative) 

    and returns 
    - the slice thickness and number of slices to match the GUI prescription
    - the required SMS FOV and the Start and End locations for where the SMS sequence should be prescribed
    - the actual locations where each slice will be acquired at.

    Ex: `python sms_utils.py calc_rx 3 33.7,-144.4` will return 
    ```
        Slice thickness: 2 mm
        Number of slices: 90
        SMS FOV: 267.15 mm
        SMS prescription location: [-144.4, 33.6]
        Slice locations (mm S-I): [33.7, -55.4, -144.4]
    ```
    For my research purposes, I was comparing the SMS sequence with 2D single slice product sequences so I ran those first, got the prescription Start/End locations, and then fed those into my script to decide how to adjust the SMS FOV to match those slice locaitons. I think this is a good idea in general to do as these SMS images are reconstructed offline and the product sequences function also function as a quick check that you're prescribing in the correct anatomical locations.
    
4. Overall, this is a very inconvenient and highly error prone method of prescription so it would be advisable to try and solve this issue, especially if you're considering on implementing this sequence clinically. Ideally, PCVIPR's 2D mode could be fixed such that this could be prescribed as a normal 2D multislice acquisition like the product SMS sequences.

## Reconstruction
After acquisition, the PCVIPR sequence will output the raw data in a `ScanArchive.h5` file plus physiological gating track file. This format can be reconstructed using the C++ based reconstruction framework but is incompatible with this Python-based reconstruction so we need to convert this file to a more open one. We will use the C++ based reconstruction framework to do this

1. Run a simple pcvipr recon with the `-export_kdata` and `-export_smaps` options 
    
    Ex: `pcvipr_recon -export_kdata -export_smaps -pils -rcframes 1 -threads 32 -out_folder SMS_2DPC`
    - If you used the autorecon 9426 script I wrote, this step will automatically be done as part of the script

2. This will output a folder SMS_2DPC which contains a file called `MRI_Raw.h5`. This contains all the raw data plus gating track data which is compatible with the Python-based reconstruction.
    - For the reconstruction, you will also need a file called `sms_params.txt` in the same folder as `MRI_Raw.h5`. This file should contain two lines:
        ```
        sms_factor X
        sms_fov Y
        ```

        If you are using the autorecon script I wrote, this file will automatically be created during the initial pcvipr recon, otherwise you can pull this info from the `opuser28` and `opuser29` variables of the header of the ScanArchive file.
    - Alternatively, you can pass these values in manually with the `--sms_factor` and `--sms_fov` flags during reconstruction.

3. To run a recon, use the `llr_recon_flow.py` file and pass in the `--filename <path/to/MRI_Raw.h5>` argument.

    Ex: `python llr_recon_flow.py --filename MRI_Raw.h5 --sms_factor 3 --sms_fov 312 --gate_type ecg --frames 40 --resp_gate --resp_filter_window 5 --venc 1500 --smap_type lowres --lp_frac 0.65 --coil_batch_size 20 --compress_coils 20 --flow_processing --recon_type sense --max_iter 30 --lamda 0.0001 --c_format --device 0`

    - Note: as of the writing of this document, the SMS reconstruction is compatible with the following recon types: pils, sense, wavelet.
    









