function data = rawDataLabel(dataRaw)

dataNum = length(fieldnames(dataRaw));
fprintf('Number of Data = %d \n', dataNum);

if dataNum == 34
    data.Time = dataRaw.data1/1000; data.Time = data.Time - data.Time(1);

    data.right.Time = data.Time;
    data.right.Angle = dataRaw.data2; % [deg]
    data.right.Velocity = dataRaw.data3 / 32; % [deg/s]
    data.right.RPM = dataRaw.data3 / 190; % [RPM]
    data.right.Current = dataRaw.data4;

    data.right.roll = dataRaw.data5;
    data.right.pitch = dataRaw.data6;
    data.right.yaw = dataRaw.data7;
    data.right.accX = dataRaw.data8;
    data.right.accY = dataRaw.data9;
    data.right.accZ = dataRaw.data10;
    data.right.gyroX = dataRaw.data11;
    data.right.gyroY = dataRaw.data12;
    data.right.gyroZ = dataRaw.data13;

    data.right.gaitCycle = dataRaw.data14;
    data.right.torqueDesired = dataRaw.data15;
    data.right.torqueMeasured = dataRaw.data16;
    data.right.motorVelCommand = dataRaw.data17;

    data.left.Time = data.Time;

    data.left.Angle = dataRaw.data18; % [deg]
    data.left.Velocity = dataRaw.data19 / 32; % [deg/s]
    data.left.RPM = dataRaw.data19 / 190; % [RPM]
    data.left.Current = dataRaw.data20;

    data.left.roll = dataRaw.data21;
    data.left.pitch = dataRaw.data22;
    data.left.yaw = dataRaw.data23;
    data.left.accX = dataRaw.data24;
    data.left.accY = dataRaw.data25;
    data.left.accZ = dataRaw.data26;
    data.left.gyroX = dataRaw.data27;
    data.left.gyroY = dataRaw.data28;
    data.left.gyroZ = dataRaw.data29;

    data.left.gaitCycle = dataRaw.data30;
    data.left.torqueDesired = dataRaw.data31;
    data.left.torqueMeasured = dataRaw.data32;
    data.left.motorVelCommand = dataRaw.data33;

    data.trailingLimbAngle = dataRaw.data34;
elseif dataNum == 35
    data.Time = dataRaw.data1 / 1000;
    data.Time = data.Time - data.Time(1);

    data.right.Time = data.Time;
    data.right.Angle = dataRaw.data2; % [deg]
    data.right.Velocity = dataRaw.data3 / 32; % [deg/s]
    data.right.RPM = dataRaw.data3 / 190; % [RPM]
    data.right.Current = dataRaw.data4;

    data.right.roll = dataRaw.data5;
    data.right.pitch = dataRaw.data6;
    data.right.yaw = dataRaw.data7;
    data.right.accX = dataRaw.data8;
    data.right.accY = dataRaw.data9;
    data.right.accZ = dataRaw.data10;
    data.right.gyroX = dataRaw.data11;
    data.right.gyroY = dataRaw.data12;
    data.right.gyroZ = dataRaw.data13;

    data.right.gaitCycle = dataRaw.data14;
    data.right.torqueDesired = dataRaw.data15;
    data.right.torqueMeasured = dataRaw.data16;
    data.right.motorVelCommand = dataRaw.data17;

    data.right.trailingLimbAngle = dataRaw.data18;

    data.left.Time = data.Time;

    data.left.Angle = dataRaw.data19; % [deg]
    data.left.Velocity = dataRaw.data20 / 32; % [deg/s]
    data.left.RPM = dataRaw.data20 / 190; % [RPM]
    data.left.Current = dataRaw.data21;

    data.left.roll = dataRaw.data22;
    data.left.pitch = dataRaw.data23;
    data.left.yaw = dataRaw.data24;
    data.left.accX = dataRaw.data25;
    data.left.accY = dataRaw.data26;
    data.left.accZ = dataRaw.data27;
    data.left.gyroX = dataRaw.data28;
    data.left.gyroY = dataRaw.data29;
    data.left.gyroZ = dataRaw.data30;

    data.left.gaitCycle = dataRaw.data31;
    data.left.torqueDesired = dataRaw.data32;
    data.left.torqueMeasured = dataRaw.data33;
    data.left.motorVelCommand = dataRaw.data34;

    data.left.trailingLimbAngle = dataRaw.data35;

elseif dataNum == 37
    data.Time = dataRaw.data1 / 1000;
    data.Time = data.Time - data.Time(1);

    data.right.Time = data.Time;
    data.right.Angle = dataRaw.data2; % [deg]
    data.right.Velocity = dataRaw.data3 / 32; % [deg/s]
    data.right.RPM = dataRaw.data3 / 190; % [RPM]
    data.right.Current = dataRaw.data4;

    data.right.load = dataRaw.data5;
    data.right.roll = dataRaw.data6;
    data.right.pitch = dataRaw.data7;
    data.right.yaw = dataRaw.data8;
    data.right.accX = dataRaw.data9;
    data.right.accY = dataRaw.data10;
    data.right.accZ = dataRaw.data11;
    data.right.gyroX = dataRaw.data12;
    data.right.gyroY = dataRaw.data13;
    data.right.gyroZ = dataRaw.data14;

    data.right.gaitCycle = dataRaw.data15;
    data.right.torqueDesired = dataRaw.data16;
    data.right.torqueMeasured = dataRaw.data17;
    data.right.motorCommand = dataRaw.data18;
    data.right.trailingLimbAngle = dataRaw.data19;

    data.left.Time = data.Time;
    data.left.Angle = dataRaw.data20; % [deg]
    data.left.Velocity = dataRaw.data21 / 32; % [deg/s]
    data.left.RPM = dataRaw.data21 / 190; % [RPM]
    data.left.Current = dataRaw.data22;

    data.left.load = dataRaw.data23;
    data.left.roll = dataRaw.data24;
    data.left.pitch = dataRaw.data25;
    data.left.yaw = dataRaw.data26;
    data.left.accX = dataRaw.data27;
    data.left.accY = dataRaw.data28;
    data.left.accZ = dataRaw.data29;
    data.left.gyroX = dataRaw.data30;
    data.left.gyroY = dataRaw.data31;
    data.left.gyroZ = dataRaw.data32;

    data.left.gaitCycle = dataRaw.data33;
    data.left.torqueDesired = dataRaw.data34;
    data.left.torqueMeasured = dataRaw.data35;
    data.left.motorCommand = dataRaw.data36;
    data.left.trailingLimbAngle = dataRaw.data37;

elseif dataNum == 39
    data.Time = dataRaw.data1 / 1000;
    data.Time = data.Time - data.Time(1);

    data.right.Time = data.Time;
    data.right.Angle = dataRaw.data2; % [deg]
    data.right.Velocity = dataRaw.data3 / 32; % [deg/s]
    data.right.RPM = dataRaw.data3 / 190; % [RPM]
    data.right.Current = dataRaw.data4;

    data.right.Temp = dataRaw.data5;

    data.right.load = dataRaw.data6;
    data.right.roll = dataRaw.data7;
    data.right.pitch = dataRaw.data8;
    data.right.yaw = dataRaw.data9;
    data.right.accX = dataRaw.data10;
    data.right.accY = dataRaw.data11;
    data.right.accZ = dataRaw.data12;
    data.right.gyroX = dataRaw.data13;
    data.right.gyroY = dataRaw.data14;
    data.right.gyroZ = dataRaw.data15;

    data.right.gaitCycle = dataRaw.data16;
    data.right.torqueDesired = dataRaw.data17;
    data.right.torqueMeasured = dataRaw.data18;
    data.right.motorCommand = dataRaw.data19;
    data.right.trailingLimbAngle = dataRaw.data20;

    data.left.Time = data.Time;
    data.left.Angle = dataRaw.data21; % [deg]
    data.left.Velocity = dataRaw.data22 / 32; % [deg/s]
    data.left.RPM = dataRaw.data22 / 190; % [RPM]
    data.left.Current = dataRaw.data23;

    data.left.Temp = dataRaw.data24;

    data.left.load = dataRaw.data25;
    data.left.roll = dataRaw.data26;
    data.left.pitch = dataRaw.data27;
    data.left.yaw = dataRaw.data28;
    data.left.accX = dataRaw.data29;
    data.left.accY = dataRaw.data30;
    data.left.accZ = dataRaw.data31;
    data.left.gyroX = dataRaw.data32;
    data.left.gyroY = dataRaw.data33;
    data.left.gyroZ = dataRaw.data34;

    data.left.gaitCycle = dataRaw.data35;
    data.left.torqueDesired = dataRaw.data36;
    data.left.torqueMeasured = dataRaw.data37;
    data.left.motorCommand = dataRaw.data38;
    data.left.trailingLimbAngle = dataRaw.data39;

elseif dataNum == 43
    data.Time = dataRaw.data1 / 1000;
    data.Time = data.Time - data.Time(1);

    data.right.Time = data.Time;
    data.right.Angle = dataRaw.data2; % [deg]
    data.right.Velocity = dataRaw.data3 / 32; % [deg/s]
    data.right.RPM = dataRaw.data3 / 190; % [RPM]
    data.right.Current = dataRaw.data4;

    data.right.Temp = dataRaw.data5;

    data.right.load = dataRaw.data6;
    data.right.roll = dataRaw.data7;
    data.right.pitch = dataRaw.data8;
    data.right.yaw = dataRaw.data9;
    data.right.accX = dataRaw.data10;
    data.right.accY = dataRaw.data11;
    data.right.accZ = dataRaw.data12;
    data.right.gyroX = dataRaw.data13;
    data.right.gyroY = dataRaw.data14;
    data.right.gyroZ = dataRaw.data15;

    data.right.gaitCycle = dataRaw.data16;
    data.right.torqueDesired = dataRaw.data17;
    data.right.torqueMeasured = dataRaw.data18;
    data.right.motorCommand = dataRaw.data19;
    data.right.trailingLimbAngle = dataRaw.data20;

    data.left.Time = data.Time;
    data.left.Angle = dataRaw.data21; % [deg]
    data.left.Velocity = dataRaw.data22 / 32; % [deg/s]
    data.left.RPM = dataRaw.data22 / 190; % [RPM]
    data.left.Current = dataRaw.data23;

    data.left.Temp = dataRaw.data24;

    data.left.load = dataRaw.data25;
    data.left.roll = dataRaw.data26;
    data.left.pitch = dataRaw.data27;
    data.left.yaw = dataRaw.data28;
    data.left.accX = dataRaw.data29;
    data.left.accY = dataRaw.data30;
    data.left.accZ = dataRaw.data31;
    data.left.gyroX = dataRaw.data32;
    data.left.gyroY = dataRaw.data33;
    data.left.gyroZ = dataRaw.data34;

    data.left.gaitCycle = dataRaw.data35;
    data.left.torqueDesired = dataRaw.data36;
    data.left.torqueMeasured = dataRaw.data37;
    data.left.motorCommand = dataRaw.data38;
    data.left.trailingLimbAngle = dataRaw.data39;
    data.eStop = dataRaw.data40;
    data.eStop2 = dataRaw.data41;
    data.eStop3 = dataRaw.data42;
    data.eStop4 = dataRaw.data43;
    


elseif dataNum == 47
    time = dataRaw.data1 / 1000;
    time = time - time(1);
    data.right.Time = time;
    data.right.motorAngle = dataRaw.data2; % [deg]
    data.right.motorSpeed = dataRaw.data3 / 32; % [deg/s]
    data.right.motorRPM = dataRaw.data3 / 190; % [motorRPM]
    data.right.motorCurrent = dataRaw.data4;
    data.right.load = dataRaw.data5;
    data.right.roll = dataRaw.data6;
    data.right.pitch = dataRaw.data7;
    data.right.yaw = dataRaw.data8;
    data.right.accX = dataRaw.data9;
    data.right.accY = dataRaw.data10;
    data.right.accZ = dataRaw.data11;
    data.right.gyroX = dataRaw.data12;
    data.right.gyroY = dataRaw.data13;
    data.right.gyroZ = dataRaw.data14;
    data.right.gaitCycle = dataRaw.data15;
    data.right.torqueDesired = dataRaw.data16;
    data.right.torqueMeasured = dataRaw.data17;
    data.right.motorCommand = dataRaw.data18;
    data.right.trailingLimbAngle = dataRaw.data19;
    data.right.ankleCommand = dataRaw.data20;
    data.right.ankleAngle = dataRaw.data21;
    data.right.ankleLoad = dataRaw.data22;
    data.right.ankleDisplacement = dataRaw.data23;
    data.right.ankleActuation = dataRaw.data24;
    data.left.Time = time;
    data.left.motorAngle = dataRaw.data25; % [deg]
    data.left.motorVelocity = dataRaw.data26 / 32; % [deg/s]
    data.left.motorRPM = dataRaw.data26 / 190; % [motorRPM]
    data.left.motorCurrent = dataRaw.data27;
    data.left.load = dataRaw.data28;
    data.left.roll = dataRaw.data29;
    data.left.pitch = dataRaw.data30;
    data.left.yaw = dataRaw.data31;
    data.left.accX = dataRaw.data32;
    data.left.accY = dataRaw.data33;
    data.left.accZ = dataRaw.data34;
    data.left.gyroX = dataRaw.data35;
    data.left.gyroY = dataRaw.data36;
    data.left.gyroZ = dataRaw.data37;
    data.left.gaitCycle = dataRaw.data38;
    data.left.torqueDesired = dataRaw.data39;
    data.left.torqueMeasured = dataRaw.data40;
    data.left.motorCommand = dataRaw.data41;
    data.left.trailingLimbAngle = dataRaw.data42;
    data.left.ankleCommand = dataRaw.data43;
    data.left.ankleAngle = dataRaw.data44;
    data.left.ankleLoad = dataRaw.data45;
    data.left.ankleDisplacement = dataRaw.data46;
    data.left.ankleActuation = dataRaw.data47;

elseif dataNum == 49
    time = dataRaw.data1 / 1000;
    time = time - time(1);
    data.right.Time = time;
    data.right.motorAngle = dataRaw.data2; % [deg]
    data.right.motorSpeed = dataRaw.data3 / 32; % [deg/s]
    data.right.motorRPM = dataRaw.data3 / 190; % [motorRPM]
    data.right.motorCurrent = dataRaw.data4;
    data.right.Temp = dataRaw.data5;

    data.right.load = dataRaw.data6;
    data.right.roll = dataRaw.data7;
    data.right.pitch = dataRaw.data8;
    data.right.yaw = dataRaw.data9;
    data.right.accX = dataRaw.data10;
    data.right.accY = dataRaw.data11;
    data.right.accZ = dataRaw.data12;
    data.right.gyroX = dataRaw.data13;
    data.right.gyroY = dataRaw.data14;
    data.right.gyroZ = dataRaw.data15;
    data.right.gaitCycle = dataRaw.data16;
    data.right.torqueDesired = dataRaw.data17;
    data.right.torqueMeasured = dataRaw.data18;
    data.right.motorCommand = dataRaw.data19;
    data.right.trailingLimbAngle = dataRaw.data20;
    data.right.ankleCommand = dataRaw.data21;
    data.right.ankleAngle = dataRaw.data22;
    data.right.ankleLoad = dataRaw.data23;
    data.right.ankleDisplacement = dataRaw.data24;
    data.right.ankleActuation = dataRaw.data25;
    data.left.Time = time;
    data.left.motorAngle = dataRaw.data26; % [deg]
    data.left.motorVelocity = dataRaw.data27 / 32; % [deg/s]
    data.left.motorRPM = dataRaw.data27 / 190; % [motorRPM]
    data.left.motorCurrent = dataRaw.data28;
    data.left.Temp = dataRaw.data29;
    data.left.load = dataRaw.data30;
    data.left.roll = dataRaw.data31;
    data.left.pitch = dataRaw.data32;
    data.left.yaw = dataRaw.data33;
    data.left.accX = dataRaw.data34;
    data.left.accY = dataRaw.data35;
    data.left.accZ = dataRaw.data36;
    data.left.gyroX = dataRaw.data37;
    data.left.gyroY = dataRaw.data38;
    data.left.gyroZ = dataRaw.data39;
    data.left.gaitCycle = dataRaw.data40;
    data.left.torqueDesired = dataRaw.data41;
    data.left.torqueMeasured = dataRaw.data42;
    data.left.motorCommand = dataRaw.data43;
    data.left.trailingLimbAngle = dataRaw.data44;
    data.left.ankleCommand = dataRaw.data45;
    data.left.ankleAngle = dataRaw.data46;
    data.left.ankleLoad = dataRaw.data47;
    data.left.ankleDisplacement = dataRaw.data48;
    data.left.ankleActuation = dataRaw.data49;
end


end