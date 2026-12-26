-- toolName = "TNS|IMU USB Stream|TNE"
-- EdgeTX > Hardware > Serial Port > USB-VCP to LUA

local MSP_RAW_IMU = 102
local CRSF_MSP_REQUEST = 0x7A
local CRSF_MSP_RESPONSE = 0x7B
local FC_ADDRESS = 0xC8
local RADIO_ADDRESS = 0xEA
local IMU_BYTES = 18
local CSV_HEADER = "elapsed_ms,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z\r\n"
local pollInterval = 25
local replyTimeout = 150
local sequence = 0
local nextRequest = 0
local pending = false
local sentAt = 0
local goodReplies = 0
local timeouts = 0
local lastReply = nil
local readings = nil
local status = "Waiting for Betaflight"
local firstUsbSample = nil

local function forwardImu(now)
    if type(serialWrite) ~= "function" then
        return
    end

    if not firstUsbSample then
        firstUsbSample = now
        serialWrite(CSV_HEADER)
    end

    serialWrite(string.format("%d,%d,%d,%d,%d,%d,%d\r\n",
        (now - firstUsbSample) * 10,
        readings[1], readings[2], readings[3],
        readings[4], readings[5], readings[6]))
end

local function signedWord(bytes, offset)
    local value = bytes[offset] + 256 * bytes[offset + 1]
    if value >= 32768 then
        return value - 65536
    end
    return value
end

local function receiveImu(bytes, now)
    local header = bytes[3] or 0
    local version = math.floor(header / 32) % 4
    local startsMessage = math.floor(header / 16) % 2 == 1
    if not startsMessage or (version ~= 0 and version ~= 1) then
        return
    end
    if version == 1 and bytes[5] ~= MSP_RAW_IMU then
        return
    end
    if header >= 128 then
        pending = false
        status = "Betaflight returned an MSP error"
        return
    end

    local firstByte = version == 1 and 6 or 5
    local lastByte = firstByte + IMU_BYTES - 1
    if bytes[4] ~= IMU_BYTES or #bytes < lastByte then
        return
    end

    if version == 0 then
        local checksum = bit32.bxor(IMU_BYTES, MSP_RAW_IMU)
        for offset = firstByte, lastByte do
            checksum = bit32.bxor(checksum, bytes[offset])
        end
        if bytes[lastByte + 1] ~= checksum then
            return
        end
    end

    readings = {
        signedWord(bytes, firstByte),
        signedWord(bytes, firstByte + 2),
        signedWord(bytes, firstByte + 4),
        signedWord(bytes, firstByte + 6),
        signedWord(bytes, firstByte + 8),
        signedWord(bytes, firstByte + 10),
    }
    goodReplies = goodReplies + 1
    lastReply = now
    pending = false
    status = "Receiving IMU readings"
    forwardImu(now)
end

local function pollRadio(now)
    for _ = 1, 8 do
        local frameType, bytes = crossfireTelemetryPop()
        if not frameType then
            break
        end
        if pending and frameType == CRSF_MSP_RESPONSE and bytes
            and bytes[1] == RADIO_ADDRESS and bytes[2] == FC_ADDRESS then
            receiveImu(bytes, now)
        end
    end

    if pending and now - sentAt >= replyTimeout then
        pending = false
        timeouts = timeouts + 1
        status = "No IMU reply. Check CRSF telemetry."
    end

    if not pending and now >= nextRequest then
        local queued = crossfireTelemetryPush(CRSF_MSP_REQUEST, {
            FC_ADDRESS, RADIO_ADDRESS, 0x30 + sequence, 0, MSP_RAW_IMU, MSP_RAW_IMU,
        })
        nextRequest = now + pollInterval
        if queued then
            sequence = (sequence + 1) % 16
            pending = true
            sentAt = now
        elseif queued == nil then
            status = "CRSF link unavailable"
        end
    end
end

local function run(event)
    if event == EVT_VIRTUAL_EXIT then
        return 1
    end

    local now = getTime()
    if type(crossfireTelemetryPush) == "function"
        and type(crossfireTelemetryPop) == "function" then
        pollRadio(now)
    else
        status = "CRSF Lua API unavailable"
    end

    lcd.clear()
    lcd.drawText(10, 8, "Betaflight IMU USB stream v2", MIDSIZE)
    lcd.drawText(10, 42, status)
    lcd.drawText(10, 66, string.format("Replies: %d   Timeouts: %d", goodReplies, timeouts))
    if readings then
        lcd.drawText(10, 101, string.format("Accel X/Y/Z: %d  %d  %d", readings[1], readings[2], readings[3]))
        lcd.drawText(10, 127, string.format("Gyro X/Y/Z:  %d  %d  %d", readings[4], readings[5], readings[6]))
        lcd.drawText(10, 153, string.format("Last reply: %.2f s ago", (now - lastReply) / 100))
    end
    if type(serialWrite) == "function" then
        lcd.drawText(10, 192, string.format("CSV rows handed to EdgeTX: %d", goodReplies))
    else
        lcd.drawText(10, 192, "EdgeTX serialWrite is unavailable.")
    end
    lcd.drawText(10, 216, "EXIT closes the test.")
    return 0
end

return { run = run }
