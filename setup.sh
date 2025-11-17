#!/bin/bash
# Setup script for AI Health Diagnostics Assistant

set -e

echo "=========================================="
echo "AI Health Diagnostics Assistant - Setup"
echo "=========================================="

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo -e "\n${YELLOW}Checking Python version...${NC}"
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo -e "\n${YELLOW}Creating virtual environment...${NC}"
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo -e "\n${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip

# Install backend dependencies
echo -e "\n${YELLOW}Installing backend dependencies...${NC}"
pip install -r backend/requirements.txt

# Download spaCy model
echo -e "\n${YELLOW}Downloading spaCy model...${NC}"
python -m spacy download en_core_web_sm

# Create necessary directories
echo -e "\n${YELLOW}Creating directories...${NC}"
mkdir -p data/{raw,processed,models,uploads,results/heatmaps,knowledge}
mkdir -p logs
mkdir -p frontend/dist

# Copy environment template
echo -e "\n${YELLOW}Setting up environment variables...${NC}"
if [ ! -f .env ]; then
    cp .env.example .env
    echo -e "${GREEN}Created .env file. Please update with your configuration.${NC}"
else
    echo ".env file already exists"
fi

# Setup frontend (if Node.js is available)
if command -v node &> /dev/null; then
    echo -e "\n${YELLOW}Setting up frontend...${NC}"
    cd frontend
    npm install
    cd ..
    echo -e "${GREEN}Frontend dependencies installed${NC}"
else
    echo -e "${YELLOW}Node.js not found. Skipping frontend setup.${NC}"
    echo "Install Node.js to build the frontend: https://nodejs.org/"
fi

# Make scripts executable
echo -e "\n${YELLOW}Making scripts executable...${NC}"
chmod +x scripts/*.py

echo -e "\n${GREEN}=========================================="
echo "Setup Complete!"
echo "==========================================${NC}"

echo -e "\n${YELLOW}Next steps:${NC}"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Update .env file with your configuration"
echo "3. Download datasets: python scripts/download_datasets.py --dataset all"
echo "4. Start backend: cd backend && uvicorn api.main:app --reload"
echo "5. Start frontend: cd frontend && npm run dev"
echo "6. Or use Docker: docker-compose up"

echo -e "\n${YELLOW}Documentation:${NC}"
echo "- README.md - Project overview"
echo "- docs/DATASET_GUIDE.md - Dataset instructions"
echo "- CONTRIBUTING.md - Contributing guidelines"

echo -e "\n${GREEN}Happy coding! 🏥${NC}"
