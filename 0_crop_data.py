import os
from pathlib import Path
import nibabel as nib

# given by README of the original dataset
SHERLOCK_CROPPING_RULES = {
    'Part1': {
        1: (20, 7),  2: (20, 7),  3: (20, 6),  4: (6, 13),  5: (20, 8),
        6: (20, 7),  7: (20, 6),  8: (20, 5),  9: (20, 4),  10: (20, 6),
        11: (20, 3), 12: (20, 5), 13: (20, 5), 14: (20, 6), 15: (20, 3), 16: (20, 5)
    },
    'Part2': {
        1: (20, 11), 2: (20, 7),  3: (20, 7),  4: (6, 5),   5: (20, 7),
        6: (20, 7),  7: (20, 10), 8: (20, 7),  9: (20, 8),  10: (20, 8),
        11: (20, 6), 12: (20, 7), 13: (20, 6), 14: (20, 4), 15: (20, 4), 16: (20, 6)
    }
}

def crop_4d_nifti(nii_path, save_path, session_name, subject_id):
    img = nib.load(str(nii_path))
    data = img.get_fdata()
    
    # 提取数字 (例如 sub-01 提取出 1)
    sub_int = int(''.join(filter(str.isdigit, subject_id)))
    
    if sub_int not in SHERLOCK_CROPPING_RULES[session_name]:
        print(f"Warning: Subject {sub_int} not found in rules for {session_name}.")
        return
        
    crop_begin, crop_end = SHERLOCK_CROPPING_RULES[session_name][sub_int]
    
    # (x, y, z, time)
    if crop_end > 0:
        cropped_data = data[..., crop_begin:-crop_end]
    else:
        cropped_data = data[..., crop_begin:] # if end == 0
        
    cropped_img = nib.Nifti1Image(cropped_data, img.affine, img.header)
    nib.save(cropped_img, str(save_path))
    
    print(f"[{session_name} {subject_id}] Cropped from {data.shape[-1]} to {cropped_data.shape[-1]} TRs:")
    print(f" -> Saved to {save_path.relative_to(Path(save_path).parents[2])}")
    
    return cropped_data.shape[-1]


def main():
    base_dir = Path("D:/fMRI_data")
    gift_dir = base_dir / "GIFT_analysis"
    out_dir = base_dir / "cropped_raw_data"
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for session in ["Part1", "Part2"]:
        session_in_dir = gift_dir / session
        session_out_dir = out_dir / session
        
        if not session_in_dir.exists():
            print(f"Folder {session_in_dir} not found. Skipping...")
            continue
            
        print(f"\n============= Processing {session} =============\n")
        
        session_lengths = {}
        
        for sub_dir in sorted(session_in_dir.glob("sub-*")):
            if not sub_dir.is_dir(): continue
            
            sub_id = sub_dir.name
            nii_files = list(sub_dir.glob("*.nii"))
            if not nii_files:
                continue
                
            nii_file = nii_files[0] 
            sub_out_dir = session_out_dir / sub_id
            sub_out_dir.mkdir(parents=True, exist_ok=True)
            
            out_file = sub_out_dir / f"{sub_id}_{session}_cropped.nii"
            
            new_length = crop_4d_nifti(nii_file, out_file, session, sub_id)
            if new_length is not None:
                session_lengths[sub_id] = new_length
        
        if session_lengths:
            unique_lengths = set(session_lengths.values())
            if len(unique_lengths) == 1:
                print(f"\n[SUCCESS] {session}: All {len(session_lengths)} subjects have exactly the same length: {unique_lengths.pop()} TRs.")
            else:
                print(f"\n[WARNING] {session}: Subjects have INCONSISTENT lengths!")
                for sub, l in session_lengths.items():
                    print(f"   {sub}: {l} TRs")
            
    print("\nAll done! You can now use the files in `cropped_raw_data` to rebuild your GIFT ICA workspace.")

if __name__ == "__main__":
    main()
