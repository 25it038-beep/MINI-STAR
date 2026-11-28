"""
HS AI Solutions — GitHub Push Utility (Pure Python via Dulwich)
Allows pushing commits to GitHub even without git.exe installed on PATH.
"""

import os
import sys
import getpass
from dulwich import porcelain
from dulwich.repo import Repo

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
REMOTE_URL = "https://github.com/25it038-beep/MINI-STAR.git"

def main():
    print("=" * 70)
    print("HS AI SOLUTIONS — GITHUB REPOSITORY PUSHER")
    print("=" * 70)

    repo = Repo(REPO_DIR)
    print(f"Repository directory: {REPO_DIR}")
    print(f"Target remote: {REMOTE_URL}")

    # Prompt for credentials
    username = input("Enter GitHub username [25it038-beep]: ").strip() or "25it038-beep"
    token = os.environ.get("GITHUB_TOKEN") or getpass.getpass("Enter GitHub Personal Access Token (classic with 'repo' scope): ").strip()

    if not token:
        print("Error: GitHub Token is required to authenticate push.")
        sys.exit(1)

    auth_url = f"https://{username}:{token}@github.com/{username}/MINI-STAR.git"

    print("\nPushing main branch to GitHub...")
    try:
        porcelain.push(REPO_DIR, auth_url, refspecs=[b"refs/heads/main:refs/heads/main"])
        print("\nSUCCESS: Code pushed to https://github.com/25it038-beep/MINI-STAR!")
    except Exception as e:
        print(f"Push error: {e}")
        print("\nAlternative standard CLI command:")
        print("  git push -u origin main")

if __name__ == "__main__":
    main()
