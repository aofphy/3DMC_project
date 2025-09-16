#!/bin/bash

# Script to fix large file issues with GitHub push

echo "Removing large .npy files from git history..."

# Remove large .npy files from git tracking (but keep them locally)
git rm --cached manuscript_simulation_results1/ACN-2_pathlength.npy 2>/dev/null || true
git rm --cached manuscript_simulation_results1/ACN-2_absorption.npy 2>/dev/null || true
git rm --cached manuscript_simulation_results1/ACN-4_pathlength.npy 2>/dev/null || true
git rm --cached manuscript_simulation_results1/ACN-4_absorption.npy 2>/dev/null || true
git rm --cached manuscript_simulation_results1/ACN-6_pathlength.npy 2>/dev/null || true
git rm --cached manuscript_simulation_results1/ACN-6_absorption.npy 2>/dev/null || true

echo "Files removed from git tracking but preserved locally"

# Check if .gitignore properly excludes these files
if ! grep -q "^\*.npy$" .gitignore; then
    echo "Adding *.npy to .gitignore"
    echo "*.npy" >> .gitignore
fi

# Commit the removal
git add .gitignore
git commit -m "Remove large .npy files from repository and update .gitignore

- Removed large simulation result files to comply with GitHub 100MB limit
- Files are preserved locally but excluded from version control
- Updated .gitignore to prevent future inclusion of .npy files"

echo "Changes committed. You can now push to GitHub."
echo ""
echo "The large .npy files are still available locally in manuscript_simulation_results1/"
echo "but will no longer be tracked by git."
