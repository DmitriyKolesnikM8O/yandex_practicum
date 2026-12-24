# Run all experiments inside a GPU Docker container (Docker Desktop + NVIDIA GPU required).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

docker info --format '{{.ServerVersion}}' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Docker Engine is not responding. Start Docker Desktop first.' }

$image = 'pandapick-gpu:local'
if (-not (docker images -q $image)) {
    Write-Host 'Building GPU image (first run takes a while)...'
    docker build -t $image -f docker/Dockerfile.gpu .
    if ($LASTEXITCODE -ne 0) { throw 'Image build failed.' }
}

$container = 'pandapick-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
docker run --rm -d --name $container --gpus all --ipc=host `
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false `
    -v "${root}:/workspace" $image | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Failed to create container.' }

try {
    Start-Sleep -Seconds 4
    docker exec $container nvidia-smi
    if ($LASTEXITCODE -ne 0) { throw 'GPU is not available inside the container.' }
    docker exec $container python3 -u tools/run_suite.py
    if ($LASTEXITCODE -ne 0) { throw 'Experiment suite exited with an error.' }
} finally {
    docker stop $container | Out-Null
}
Write-Host 'Done. See results/.'
