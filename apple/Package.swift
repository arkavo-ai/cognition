// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "ArkavoCognition",
    platforms: [.iOS(.v26), .macOS(.v26)],
    products: [
        .library(name: "ArkavoCognitionCore", targets: ["ArkavoCognitionCore"]),
    ],
    dependencies: [
        .package(url: "https://github.com/arkavo-org/ArkavoSensorStream", from: "0.3.0"),
    ],
    targets: [
        .target(
            name: "ArkavoCognitionCore",
            dependencies: [
                .product(name: "ArkavoSensorStream", package: "ArkavoSensorStream"),
            ],
            swiftSettings: [.enableUpcomingFeature("ApproachableConcurrency")]
        ),
        .testTarget(
            name: "ArkavoCognitionCoreTests",
            dependencies: [
                "ArkavoCognitionCore",
                .product(name: "ArkavoSensorStream", package: "ArkavoSensorStream"),
            ],
            resources: [
                .copy("Fixtures"),
            ],
            swiftSettings: [.enableUpcomingFeature("ApproachableConcurrency")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
