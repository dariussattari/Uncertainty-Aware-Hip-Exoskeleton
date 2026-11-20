function data = importFileExo(fileName)

if (fileName(end-2:end) == 'csv') 

    dataArray = table2array(readtable(fileName,'VariableNamingRule', 'preserve'));

    % Loop through each entry and store it in the structure
    for i = 2:size(dataArray,2)
        entryName = sprintf('data%d', i-1);
        data.(entryName) = dataArray(:, i);
    end

elseif (fileName(end-2:end) == 'BIN')

    data = data_processing_bin(fileName);

end

end