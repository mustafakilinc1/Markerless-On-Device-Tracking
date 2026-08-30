$ppt = New-Object -ComObject PowerPoint.Application
$presentation = $ppt.Presentations.Open("d:\Unity\RobotKeypointTraining\MR_Neuro_Exam_Recent_Changes_Presentation.pptx", [Microsoft.Office.Core.MsoTriState]::msoTrue, [Microsoft.Office.Core.MsoTriState]::msoTrue, [Microsoft.Office.Core.MsoTriState]::msoFalse)
$folder = "d:\Unity\RobotKeypointTraining\presentation_slides"
if (-not (Test-Path $folder)) {
    New-Item -ItemType Directory -Path $folder
}
$presentation.SaveAs($folder, 18)
$presentation.Close()
$ppt.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
Write-Output "Exported slides successfully"
