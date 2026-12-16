using Pkg
Pkg.activate("calval")
using CairoMakie
using CSVFiles
using CSV
using DataFrames
using Dates
using IceFloeTracker
using Images
using MLUtils
using MLJ
using Random
using StatsBase

# Once TGRS2026 is merged we can remove this line
include("../../IceFloeTracker.jl/src/Pipeline/TGRS2026.jl")

dataset = Watkins2026Dataset(;
    url="https://github.com/danielmwatkins/ice-floe-validation-dataset/",
    ref="v0.2",
    cache_dir="/tmp/Watkins2026",
    metadata_path="data/validation_dataset/validation_dataset.csv",
)

satellites = dataset.info.satellite
case_numbers = dataset.info.case_number
regions = dataset.info.region
dates = dataset.info.start_date

tc_imgs = modis_truecolor.(dataset)
fc_imgs = modis_falsecolor.(dataset)
lm_imgs = modis_landmask.(dataset)
binary_floes = validated_binary_floes.(dataset)

function fill_missing!(cases; template=Gray.(zeros(Bool, (400, 400))))
    for (idx, img) in enumerate(cases)
        if isnothing(img)
            cases[idx] = template
        end
    end
end
fill_missing!(binary_floes)
labeled_floes = label_components.(binary_floes);

preproc = TGRS2026.Preprocess()
landmasks = lm_imgs .|> r -> r .> 0;
gray_imgs = preproc.(tc_imgs, landmasks)

key = TGRS2026.Classify().key
classified = TGRS2026.Classify().(fc_imgs, landmasks)

function get_masks(classified_image)
    return Dict(k => classified_image .== key[k] for k in keys(key))
end

masks = get_masks.(classified)

# Collect the default parameters
s = TGRS2026.Segment()

function kmeans_workflow(preproc_gray, masks)

    kmeans_binarized_image = kmeans_binarization(
        preproc_gray, masks;
        cluster_selection_algorithm = r -> r["bright_ice"], 
        s.kmeans_binarization_params...
    ) .> 0
    kmeans_binarized_image = TGRS2026.clean_binary_floes(
        kmeans_binarized_image, masks; s.binary_cleanup_params...
    )

    return dist_morph_split(kmeans_binarized_image; s.floe_splitting_params...)
end

function adaptive_workflow(preproc_gray, masks)
    
    adaptive_binarized_image = binarize(
        preproc_gray, AdaptiveThreshold(; s.adaptive_binarization_params...)
    ) .> 0
    adaptive_binarized_image = TGRS2026.clean_binary_floes(
        adaptive_binarized_image, masks; s.binary_cleanup_params...
    )

    return dist_morph_split(adaptive_binarized_image; s.floe_splitting_params...)
end

kmeans_floes = kmeans_workflow.(gray_imgs, masks)
adaptive_floes = adaptive_workflow.(gray_imgs, masks)
remove_small_segments!.(kmeans_floes, 64)
remove_small_segments!.(adaptive_floes, 64)

labeled_props = TGRS2026.extended_regionprops_table.(
    labeled_floes, fc_imgs, masks)
kmeans_props = TGRS2026.extended_regionprops_table.(
    kmeans_floes, fc_imgs, masks)
adaptive_props = TGRS2026.extended_regionprops_table.(
    adaptive_floes, fc_imgs, masks)

function get_paired_data(df1, df2, labels1, labels2)
    cols = [:label1, :label2, :area_overlap, :recall, :precision, 
             :relative_area_error, :euclidean_distance, :symmetric_difference]
    df_comp = objectwise_comparison(df1, df2, labels1, labels2;
        similarity_measures=[:symmetric_difference, :euclidean_distance])
    df_comp[:, :area_overlap] = round.(Int64, df_comp[:, :precision] .* df_comp[:, :area2])
    if nrow(df_comp) == 0
        df_ = DataFrame(Dict(n => Real[] for n in cols))
    else
        df_ = combine(sdf -> sdf[argmax(sdf.area_overlap), :], groupby(df_comp, :label1))
        df_ = combine(sdf -> sdf[argmax(sdf.area_overlap), :], groupby(df_, :label2));
        df_[:, :relative_area_error] .= abs.((df_.area2 .- df_.area1) ./ df_.area1);
    end
    
    return outerjoin(df2, df_[:, cols],
        on=:label=>:label2)
end

kmeans_pairs = get_paired_data.(
    labeled_props, kmeans_props, labeled_floes, kmeans_floes)
adaptive_pairs = get_paired_data.(
    labeled_props, adaptive_props, labeled_floes, adaptive_floes)

for i in range(1, length(labeled_floes))
    for df in [kmeans_pairs[i], adaptive_pairs[i], labeled_props[i]]
        df[:, :case_number] .= case_numbers[i]
        df[:, :region] .= regions[i]
        df[:, :start_date] .= dates[i]
        df[:, :satellite] .= satellites[i]
    end
end

save("../data/validation_dataset/manual_props.csv", 
    vcat(labeled_props...))
save("../data/validation_dataset/kmeans_props.csv",  
    vcat(kmeans_pairs...))
save("../data/validation_dataset/adaptive_props.csv",  
    vcat(adaptive_pairs...))
