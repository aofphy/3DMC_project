try:
    import pyxopto
    print("Successfully imported pyxopto.")
    print("-" * 20)
    # พิมพ์ตำแหน่งของไฟล์ที่ถูก import
    print(f"Library file location: {pyxopto.__file__}")
    print("-" * 20)
    # พิมพ์รายชื่อ attributes ทั้งหมดที่มีในไลบรารี
    print("Available attributes:")
    for attr in dir(pyxopto):
        if not attr.startswith("_"):
            print(f"  - {attr}")

except ImportError:
    print("Failed to import pyxopto. The library may not be installed.")
except Exception as e:
    print(f"An error occurred: {e}")