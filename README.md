# Combo Bee

## Introduction

**Combo Bee** is a computer vision platform written in Rust. It provides built-in vision operators and a desktop canvas for building image-processing workflows. You can also ask an optional AI agent to create and run workflows in natural language.

![Screenshot](docs/screenshots/3d-sphere.jpg)

## Features

- Single-executable desktop application
- Cross-platform support
- Native rendering powered by wgpu
- Easy-to-use visual workflow engine with around 100 operators (still growing)
- AI-assisted workflow creation through local or cloud model providers

## Getting Started

### Build and Run

Build and run the application with:

```sh
cargo run --release -p combobee
```

### Create Your First Workflow

Without the agent:

1. Drag the **Random image** and **Gaussian filter** operators from the palette onto the canvas.
2. Connect the **Random image** output to the **Gaussian filter** input.
3. Click **Run** to execute the workflow, then select the **Gaussian filter** node to inspect its output.

With the agent:

1. Open the **Agent** tab, choose a provider and model, and click **Connect**.
2. Enter "Blur a random image with a Gaussian filter and run it" and press **Enter**. The agent will build and run the workflow for you.

### Open an Existing Workflow

1. Click the **Open** button in the toolbar.
2. Select a `.combob` file from the `examples` directory, such as `examples/2d-gaussian-blur.combob`.
3. Click **Run** to execute the workflow.

## Documentation

- **[Sequence Diagrams](docs/diagrams/README.md)** — Visual walkthroughs of host requests, agent turns, workflow runs, and event resynchronization.
