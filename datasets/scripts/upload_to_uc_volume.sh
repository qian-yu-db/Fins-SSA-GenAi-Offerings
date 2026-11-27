#!/bin/bash

# Script: upload_to_uc_volume.sh
# Description: Upload data from local datasets directory to Databricks Unity Catalog volume
# Usage: ./upload_to_uc_volume.sh <profile> <catalog> <schema> <volume> <local_path>
# Example: ./upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets ./accident_images

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to display help
show_help() {
    echo "Usage: $0 <profile> <catalog> <schema> <volume> <local_path>"
    echo ""
    echo "Upload data from local directory to Databricks Unity Catalog volume"
    echo ""
    echo "Arguments:"
    echo "  profile      Databricks CLI profile (e.g., DEFAULT)"
    echo "  catalog      Unity Catalog name (e.g., fins_genai)"
    echo "  schema       Schema name within the catalog (e.g., call_center)"
    echo "  volume       Volume name within the schema (e.g., datasets)"
    echo "  local_path   Local directory path to upload (e.g., ./accident_images)"
    echo ""
    echo "Example:"
    echo "  $0 DEFAULT fins_genai call_center datasets ./accident_images"
    echo ""
    echo "The script will:"
    echo "  1. Check if the specified UC volume exists"
    echo "  2. Create the volume if it doesn't exist"
    echo "  3. Upload data preserving subdirectory structure"
    exit 0
}

# Check if help is requested
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    show_help
fi

# Validate number of arguments
if [ $# -ne 5 ]; then
    print_error "Invalid number of arguments"
    echo ""
    show_help
fi

# Assign arguments to variables
PROFILE="$1"
CATALOG="$2"
SCHEMA="$3"
VOLUME="$4"
LOCAL_PATH="$5"

# Validate local path exists
if [ ! -e "$LOCAL_PATH" ]; then
    print_error "Local path does not exist: $LOCAL_PATH"
    exit 1
fi

# Convert local path to absolute path if it's relative
LOCAL_PATH_ABS=$(cd "$(dirname "$LOCAL_PATH")" && pwd)/$(basename "$LOCAL_PATH")

# Extract subdirectory name (last part of the path)
SUBDIR_NAME=$(basename "$LOCAL_PATH_ABS")

# Construct the full volume name (three-level name)
VOLUME_FULL_NAME="${CATALOG}.${SCHEMA}.${VOLUME}"

# Construct the target path in UC volume
# Format: /Volumes/catalog/schema/volume/subdirectory/
TARGET_PATH="/Volumes/${CATALOG}/${SCHEMA}/${VOLUME}/${SUBDIR_NAME}/"

print_info "Starting upload process..."
print_info "Profile: $PROFILE"
print_info "Catalog: $CATALOG"
print_info "Schema: $SCHEMA"
print_info "Volume: $VOLUME"
print_info "Local Path: $LOCAL_PATH_ABS"
print_info "Subdirectory: $SUBDIR_NAME"
print_info "Target Path: $TARGET_PATH"
echo ""

# Function to check if volume exists
check_volume_exists() {
    print_info "Checking if volume exists: $VOLUME_FULL_NAME"

    # Try to read the volume, capture both stdout and stderr
    if databricks volumes read "$VOLUME_FULL_NAME" --profile "$PROFILE" &>/dev/null; then
        print_success "Volume exists: $VOLUME_FULL_NAME"
        return 0
    else
        print_warning "Volume does not exist: $VOLUME_FULL_NAME"
        return 1
    fi
}

# Function to create volume
create_volume() {
    print_info "Creating volume: $VOLUME_FULL_NAME"

    # Create the volume as a MANAGED volume
    if databricks volumes create "$CATALOG" "$SCHEMA" "$VOLUME" MANAGED --profile "$PROFILE"; then
        print_success "Volume created successfully: $VOLUME_FULL_NAME"
        return 0
    else
        print_error "Failed to create volume: $VOLUME_FULL_NAME"
        print_error "Please ensure you have the necessary permissions and that the catalog and schema exist"
        return 1
    fi
}

# Function to clean hidden files from directory
clean_hidden_files() {
    local dir="$1"
    print_info "Removing hidden files (.DS_Store, ._, etc.) from source directory..."

    # Remove .DS_Store files
    find "$dir" -name ".DS_Store" -type f -delete 2>/dev/null
    # Remove ._ resource fork files
    find "$dir" -name "._*" -type f -delete 2>/dev/null
    # Remove other common hidden files
    find "$dir" -name ".Spotlight-*" -type d -exec rm -rf {} + 2>/dev/null
    find "$dir" -name ".Trashes" -type d -exec rm -rf {} + 2>/dev/null

    print_success "Hidden files cleaned"
}

# Function to upload files
upload_files() {
    print_info "Starting file upload..."
    print_info "Source: $LOCAL_PATH_ABS"
    print_info "Destination: dbfs:$TARGET_PATH"

    # Check if local path is a directory or file
    if [ -d "$LOCAL_PATH_ABS" ]; then
        # Clean hidden files before upload
        clean_hidden_files "$LOCAL_PATH_ABS"

        # Directory - use recursive copy
        print_info "Uploading directory recursively..."
        if databricks fs cp "$LOCAL_PATH_ABS" "dbfs:$TARGET_PATH" --recursive --overwrite --profile "$PROFILE"; then
            print_success "Files uploaded successfully!"
        else
            print_error "Failed to upload files"
            return 1
        fi
    else
        # Single file - check if it's a hidden file
        local filename=$(basename "$LOCAL_PATH_ABS")
        if [[ "$filename" == .* ]]; then
            print_warning "Skipping hidden file: $filename"
            return 0
        fi

        print_info "Uploading single file..."
        if databricks fs cp "$LOCAL_PATH_ABS" "dbfs:$TARGET_PATH" --overwrite --profile "$PROFILE"; then
            print_success "File uploaded successfully!"
        else
            print_error "Failed to upload file"
            return 1
        fi
    fi

    return 0
}

# Main execution
main() {
    # Step 1: Check if volume exists
    if ! check_volume_exists; then
        # Step 2: Create volume if it doesn't exist
        if ! create_volume; then
            print_error "Aborting upload due to volume creation failure"
            exit 1
        fi
        # Add a small delay to ensure volume is fully created
        sleep 2
    fi

    # Step 3: Upload files
    if upload_files; then
        print_success "Upload completed successfully!"
        print_info "Files are now available at: dbfs:$TARGET_PATH"

        # Optional: List the uploaded files
        print_info "Listing uploaded files..."
        databricks fs ls "dbfs:$TARGET_PATH" --profile "$PROFILE" 2>/dev/null | head -10

        echo ""
        print_success "All operations completed successfully!"
    else
        print_error "Upload failed"
        exit 1
    fi
}

# Check if databricks CLI is installed
if ! command -v databricks &> /dev/null; then
    print_error "Databricks CLI is not installed or not in PATH"
    print_info "Please install Databricks CLI first: pip install databricks-cli"
    exit 1
fi

# Run main function
main