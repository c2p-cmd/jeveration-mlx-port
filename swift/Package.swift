// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Jeveration",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "Jeveration", targets: ["Jeveration"]),
        .executable(name: "jeveration-generate", targets: ["jeveration-generate"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0", traits: []),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .target(
            name: "Jeveration",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            resources: [.copy("Resources/clip_merges.txt")],
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "jeveration-generate", dependencies: ["Jeveration"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(
            name: "JeverationTests", dependencies: ["Jeveration", .product(name: "MLXNN", package: "mlx-swift")],
            resources: [.copy("tokens.json")],
            swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
