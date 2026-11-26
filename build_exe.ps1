# SmartSpend - build a Windows app folder with PyInstaller.
# Run from the project root with the virtual environment active:
#     .\build_exe.ps1
# Output: dist\SmartSpend\SmartSpend.exe  (zip the whole dist\SmartSpend folder to share it)
# User data is stored in %APPDATA%\SmartSpend, not next to the .exe.

pip install pyinstaller

pyinstaller --noconfirm --clean --windowed --onedir `
    --name SmartSpend `
    --add-data "ml/data;ml/data" `
    --collect-data customtkinter `
    --collect-data reportlab `
    --collect-submodules sklearn `
    --hidden-import openpyxl `
    --hidden-import xlrd `
    main.py

if ($LASTEXITCODE -eq 0) {
    Compress-Archive -Path dist\SmartSpend -DestinationPath dist\SmartSpend-Windows.zip -Force
    Write-Host "`nBuilt dist\SmartSpend\SmartSpend.exe and dist\SmartSpend-Windows.zip"
}
