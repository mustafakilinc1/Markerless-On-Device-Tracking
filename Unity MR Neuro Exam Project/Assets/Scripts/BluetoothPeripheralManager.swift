import Foundation
import CoreBluetooth
import OSLog
import Combine

#if canImport(AppKit)
import AppKit
#elseif canImport(UIKit)
import UIKit
#endif

struct LogMessage: Identifiable {
    let id = UUID()
    let timestamp = Date()
    let message: String
}

class BluetoothPeripheralManager: NSObject, ObservableObject, CBPeripheralManagerDelegate {
    @Published var logs: [LogMessage] = []
    @Published var isAdvertising = false
    @Published var connectedCentrals = 0
    @Published var currentAngle: Double = 0.0
    
    private var peripheralManager: CBPeripheralManager!
    private var dataCharacteristic: CBMutableCharacteristic?
    
    private let serviceUUID = CBUUID(string: "0000FFE0-0000-1000-8000-00805F9B34FB")
    private let characteristicUUID = CBUUID(string: "0000FFE1-0000-1000-8000-00805F9B34FB")
    
    private var dispatchTimer: DispatchSourceTimer?
    private let timerQueue = DispatchQueue(label: "com.hm10sim.timer", qos: .userInteractive)
    private var subscribedCentrals: Set<CBCentral> = []
    
    private var csvData: [(time: Double, angle: Double)] = []
    private var csvIndex: Int = 0
    private var pendingData: Data?
    private var simulationStartTime: UInt64 = 0
    private var csvStartTime: Double = 0
    
    override init() {
        super.init()
        peripheralManager = CBPeripheralManager(delegate: self, queue: nil)
        loadCSVData()
    }
    
    private func loadCSVData() {
        let assetName = "joint_data"
        var data: Data? = nil
        
        #if os(macOS)
        data = NSDataAsset(name: NSDataAsset.Name(assetName))?.data
        #else
        data = NSDataAsset(name: assetName)?.data
        #endif
        
        guard let data = data, let string = String(data: data, encoding: .utf8) else {
            addLog("Warning: Could not find \(assetName) in assets.")
            return
        }
        
        let lines = string.components(separatedBy: .newlines)
        for line in lines.dropFirst() {
            let cols = line.components(separatedBy: ",")
            if cols.count >= 2, let t = Double(cols[0]), let a = Double(cols[1]) {
                csvData.append((t, a))
            }
        }
        
        if let first = csvData.first {
            DispatchQueue.main.async {
                self.currentAngle = first.angle
            }
        }
        
        addLog("Loaded \(csvData.count) rows of CSV data.")
    }
    
    private func addLog(_ message: String) {
        let log = LogMessage(message: message)
        DispatchQueue.main.async {
            self.logs.insert(log, at: 0)
        }
        print(message)
    }
    
    func peripheralManagerDidUpdateState(_ peripheral: CBPeripheralManager) {
        switch peripheral.state {
        case .poweredOn:
            addLog("Bluetooth is powered ON. Setting up service.")
            setupService()
            startAdvertising()
        case .poweredOff:
            addLog("Bluetooth is powered OFF.")
            stopAdvertising()
        case .unsupported:
            addLog("Bluetooth is unsupported on this device.")
        case .unauthorized:
            addLog("Bluetooth is unauthorized.")
        case .resetting:
            addLog("Bluetooth is resetting.")
        case .unknown:
            addLog("Bluetooth state is unknown.")
        @unknown default:
            addLog("A previously unknown peripheral manager state occurred.")
        }
    }
    
    private func setupService() {
        let characteristic = CBMutableCharacteristic(
            type: characteristicUUID,
            properties: [.notify, .writeWithoutResponse],
            value: nil,
            permissions: [.readable, .writeable]
        )
        self.dataCharacteristic = characteristic
        
        let service = CBMutableService(type: serviceUUID, primary: true)
        service.characteristics = [characteristic]
        
        peripheralManager.add(service)
    }
    
    private func startAdvertising() {
        guard peripheralManager.state == .poweredOn else { return }
        let advertisementData: [String: Any] = [
            CBAdvertisementDataServiceUUIDsKey: [serviceUUID],
            CBAdvertisementDataLocalNameKey: "HM-10 Simulation"
        ]
        peripheralManager.startAdvertising(advertisementData)
        isAdvertising = true
        addLog("Started advertising HM-10 Simulation.")
    }
    
    private func stopAdvertising() {
        peripheralManager.stopAdvertising()
        isAdvertising = false
        addLog("Stopped advertising.")
    }
    
    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral, didSubscribeTo characteristic: CBCharacteristic) {
        addLog("Central subscribed: \(central.identifier)")
        subscribedCentrals.insert(central)
        DispatchQueue.main.async {
            self.connectedCentrals = self.subscribedCentrals.count
        }
        
        if dispatchTimer == nil {
            startSimulation()
        }
    }
    
    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral, didUnsubscribeFrom characteristic: CBCharacteristic) {
        addLog("Central unsubscribed: \(central.identifier)")
        subscribedCentrals.remove(central)
        DispatchQueue.main.async {
            self.connectedCentrals = self.subscribedCentrals.count
        }
        
        if subscribedCentrals.isEmpty {
            stopSimulation()
        }
    }
    
    func peripheralManager(_ peripheral: CBPeripheralManager, didReceiveWrite requests: [CBATTRequest]) {
        for request in requests {
            if request.characteristic.uuid == characteristicUUID {
                if let value = request.value, let stringValue = String(data: value, encoding: .utf8) {
                    addLog("Received data from central: \(stringValue)")
                } else {
                    addLog("Received unknown data from central")
                }
            }
        }
    }
    
    private func startSimulation() {
        guard !csvData.isEmpty else {
            addLog("No CSV data available for simulation.")
            return
        }
        
        csvIndex = 0
        csvStartTime = csvData[0].time
        simulationStartTime = mach_absolute_time()
        pendingData = nil
        
        // CSV data is at 1 kHz (1 ms between rows). Use a precise dispatch timer.
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: timerQueue)
        // 1 ms interval, 0 leeway for maximum precision
        timer.schedule(deadline: .now(), repeating: .milliseconds(1), leeway: .never)
        timer.setEventHandler { [weak self] in
            self?.sendNextDataPoint()
        }
        timer.resume()
        dispatchTimer = timer
        
        addLog("Starting data simulation (1 kHz — matching HM-10 capture rate)")
    }
    
    private func stopSimulation() {
        addLog("Stopping data simulation")
        dispatchTimer?.cancel()
        dispatchTimer = nil
        csvIndex = 0
        pendingData = nil
    }
    
    /// Mach timebase for converting mach_absolute_time to nanoseconds.
    private static let machTimebase: mach_timebase_info_data_t = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return info
    }()
    
    private func elapsedSeconds() -> Double {
        let elapsed = mach_absolute_time() - simulationStartTime
        let nanos = elapsed * UInt64(Self.machTimebase.numer) / UInt64(Self.machTimebase.denom)
        return Double(nanos) / 1_000_000_000.0
    }
    
    private func sendNextDataPoint() {
        guard let dataCharacteristic = dataCharacteristic else { return }
        guard csvIndex < csvData.count else {
            // Loop back to start for continuous playback
            csvIndex = 0
            simulationStartTime = mach_absolute_time()
            return
        }
        
        // Advance csvIndex to match real elapsed time (keeps in sync if a tick was missed)
        let elapsed = elapsedSeconds()
        let targetTime = csvStartTime + elapsed
        
        while csvIndex < csvData.count - 1 && csvData[csvIndex].time < targetTime {
            csvIndex += 1
        }
        
        guard csvIndex < csvData.count else { return }
        
        let angle = csvData[csvIndex].angle
        
        // Throttle UI updates to ~60 Hz to avoid overwhelming SwiftUI
        // (every 16th tick at 1 kHz ≈ 62.5 Hz)
        if csvIndex % 16 == 0 {
            DispatchQueue.main.async {
                self.currentAngle = angle
            }
        }
        
        let csvString = String(format: "%.2f\n", angle)
        guard let data = csvString.data(using: .utf8) else { return }
        
        let success = peripheralManager.updateValue(data, for: dataCharacteristic, onSubscribedCentrals: Array(subscribedCentrals))
        if !success {
            // BLE transmit queue is full — stash for retry in peripheralManagerIsReady
            pendingData = data
        }
        
        csvIndex += 1
    }
    
    /// Called when the BLE transmit queue has space again after a failed updateValue.
    func peripheralManagerIsReady(toUpdateSubscribers peripheral: CBPeripheralManager) {
        guard let dataCharacteristic = dataCharacteristic,
              let data = pendingData else { return }
        pendingData = nil
        _ = peripheralManager.updateValue(data, for: dataCharacteristic, onSubscribedCentrals: Array(subscribedCentrals))
    }
}
