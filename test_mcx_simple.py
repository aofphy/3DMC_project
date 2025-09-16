#!/usr/bin/env python3
"""
Minimal MCX test to diagnose NaN flux issue
"""
import numpy as np
import importlib

# Import pmcxcl
pmcxcl = importlib.import_module('pmcxcl')

def test_mcx_minimal():
    """Test MCX with the simplest possible configuration"""
    print("=" * 60)
    print("MCX MINIMAL TEST")
    print("=" * 60)
    
    # Create tiny 10x10x10 uniform volume
    vol = np.ones((10, 10, 10), dtype=np.uint8)
    
    # Very simple optical properties
    props = np.array([
        [0.0, 0.0, 1.0, 1.0],     # medium 0: air
        [0.01, 1.0, 0.9, 1.37],   # medium 1: weak absorption, some scattering
    ], dtype=float)
    
    # Minimal configuration
    cfg = {
        'nphoton': 10000,
        'vol': vol,
        'tstart': 0.0,
        'tstep': 1e-9,
        'tend': 1e-9,  # single time bin
        'srcpos': [5, 5, 0, 1],   # center top
        'srcdir': [0, 0, 1, 0],   # pointing down
        'srctype': 'pencil',
        'prop': props,
        'unitinmm': 0.1,          # 100 μm voxels
        'seed': 1234,
        'issrcnorm': 1,
        'isreflect': 0,           # no reflection
    }
    
    print("Configuration:")
    for key, val in cfg.items():
        if key == 'vol':
            print(f"  {key}: shape {val.shape}, dtype {val.dtype}")
        elif key == 'prop':
            print(f"  {key}: shape {val.shape}")
            print(f"    medium 0: μa={val[0,0]}, μs={val[0,1]}, g={val[0,2]}, n={val[0,3]}")
            print(f"    medium 1: μa={val[1,0]}, μs={val[1,1]}, g={val[1,2]}, n={val[1,3]}")
        else:
            print(f"  {key}: {val}")
    
    print("\nRunning MCX...")
    try:
        res = pmcxcl.run(cfg)
        print("MCX completed successfully!")
        
        # Check results
        flux = res.get('flux')
        if flux is None:
            print("ERROR: No flux in results")
            return False
            
        print(f"Flux shape: {flux.shape}")
        print(f"Flux dtype: {flux.dtype}")
        
        # Check for NaN/inf
        total_elements = flux.size
        finite_elements = np.sum(np.isfinite(flux))
        nan_elements = np.sum(np.isnan(flux))
        inf_elements = np.sum(np.isinf(flux))
        
        print(f"Total elements: {total_elements}")
        print(f"Finite elements: {finite_elements}")
        print(f"NaN elements: {nan_elements}")
        print(f"Inf elements: {inf_elements}")
        
        if finite_elements > 0:
            finite_flux = flux[np.isfinite(flux)]
            print(f"Finite flux range: {np.min(finite_flux):.3e} to {np.max(finite_flux):.3e}")
            print(f"Total finite flux: {np.sum(finite_flux):.3e}")
            print("SUCCESS: MCX produced valid flux values!")
            return True
        else:
            print("ERROR: All flux values are NaN or infinite")
            return False
            
    except Exception as e:
        print(f"ERROR: MCX failed with exception: {e}")
        return False

def test_mcx_variations():
    """Test several variations to find what works"""
    print("\n" + "=" * 60)
    print("TESTING VARIATIONS")
    print("=" * 60)
    
    variations = [
        ("issrcnorm=0", {'issrcnorm': 0}),
        ("no seed", {'seed': -1}),
        ("air start", {'srcpos': [5, 5, -1, 1]}),
        ("isreflect=1", {'isreflect': 1}),
        ("different unitinmm", {'unitinmm': 1.0}),
    ]
    
    base_vol = np.ones((10, 10, 10), dtype=np.uint8)
    base_props = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [0.01, 1.0, 0.9, 1.37],
    ], dtype=float)
    
    base_cfg = {
        'nphoton': 10000,
        'vol': base_vol,
        'tstart': 0.0,
        'tstep': 1e-9,
        'tend': 1e-9,
        'srcpos': [5, 5, 0, 1],
        'srcdir': [0, 0, 1, 0],
        'srctype': 'pencil',
        'prop': base_props,
        'unitinmm': 0.1,
        'seed': 1234,
        'issrcnorm': 1,
        'isreflect': 0,
    }
    
    for name, changes in variations:
        print(f"\nTesting: {name}")
        cfg = base_cfg.copy()
        cfg.update(changes)
        
        try:
            res = pmcxcl.run(cfg)
            flux = res.get('flux')
            if flux is not None:
                finite_count = np.sum(np.isfinite(flux))
                total_flux = np.sum(flux[np.isfinite(flux)]) if finite_count > 0 else 0
                print(f"  Result: {finite_count}/{flux.size} finite, total={total_flux:.3e}")
            else:
                print("  Result: No flux returned")
        except Exception as e:
            print(f"  Result: Failed with {e}")

if __name__ == '__main__':
    success = test_mcx_minimal()
    if not success:
        test_mcx_variations()
    print("\nTest complete.")
