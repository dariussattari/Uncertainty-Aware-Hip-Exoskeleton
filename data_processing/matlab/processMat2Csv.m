function processBin2Mat(folder_path)
%% Simple BIN → MAT export
bin_files   = dir(fullfile(folder_path, '*.BIN'));

for i = 1:numel(bin_files)
    bin_file_path = fullfile(bin_files(i).folder, bin_files(i).name);

    % --- Load & label (your custom functions) ---
    data = data_processing_bin(bin_file_path);
    data = rawDataLabel(data);

    % --- MAT filename (same base name, .mat extension) ---
    [~, nameNoExt] = fileparts(bin_files(i).name);
    mat_filename = fullfile(folder_path, [nameNoExt '.mat']);

    % --- Save directly ---
    save(mat_filename, 'data');

    fprintf('Saved: %s\n', mat_filename);
end

disp('All BIN files exported to MAT.');
end