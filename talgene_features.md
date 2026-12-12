# Talgene Rust

Talgene is a framework to build genetic algorithm implementations.

I want you to look at an old project of mine, written in Crystal: `~/code/libraries/talgene/`. That is a functional, minimal abstraction layer.

I want this framework/toolkit to be full featured: agents (genome) fitness / solution, generations, genome crossings and offsprings.

For a more comprehensive list of tools supported / available from the library, consult https://github.com/ElsevierSoftwareX/SOFTX-D-24-00583 .

I want you to rebuild this concept from scratch in Rust. I don't want a port from Crystal nor Python, I want a full reimplementation according to idioms and design patterns used in Rust.

## Notes

- Usability and hergonomics must be the most important features;
- Performance should be a first-class citizen for this project as well;
- Third party dependencies should be kept to a minimum (maybe add them as optional when trying to implement a specific feature; e.g.: `serde` to serialize genomes and so on);
- Always write unit tests for methods to ensure good code coverage;
