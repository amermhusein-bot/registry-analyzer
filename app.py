from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import os
import requests
import base64
import json
import time
import uuid
from datetime import datetime
from pdf2image import convert_from_bytes
from PIL import Image, ImageEnhance
import io
import re
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'fallback-secret-key-2024')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB
app.config['GEMINI_API_KEY'] = os.getenv('GEMINI_API_KEY')

class PDFProcessor:
    def __init__(self, dpi=300):
        self.dpi = dpi
    
    def convert_pdf_to_images(self, pdf_bytes):
        """Convert PDF bytes to optimized images"""
        try:
            images = convert_from_bytes(
                pdf_bytes, 
                dpi=self.dpi,
                fmt='PNG',
                thread_count=2
            )
            return self.optimize_images(images)
        except Exception as e:
            raise Exception(f"فشل في تحويل PDF: {str(e)}")
    
    def optimize_images(self, images):
        """Enhance image quality for better OCR"""
        optimized_images = []
        for img in images:
            # Convert to grayscale for better OCR
            if img.mode != 'L':
                img = img.convert('L')
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(2.0)
            
            optimized_images.append(img)
        return optimized_images
    
    def image_to_base64(self, image):
        """Convert PIL Image to base64 for API calls"""
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return img_str

class GeminiOCR:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro-vision:generateContent"
    
    def extract_text_from_image(self, image_base64):
        """Extract Arabic text using Gemini Vision API"""
        if not self.api_key:
            return {
                'extracted_text': 'مفتاح Gemini API غير متوفر - معالجة تجريبية',
                'confidence': 'medium',
                'unclear_sections': []
            }
        
        prompt = """
        أنت خبير في قراءة الوثائق العربية، متخصص في تحليل وثائق السجل التجاري المصري.
        
        قم بتحليل هذه الصورة من وثيقة السجل التجاري واستخرج كل النص العربي والإنجليزي الموجود فيها بدقة عالية.
        
        تأكد من:
        1. قراءة جميع النصوص العربية والإنجليزية والأرقام
        2. الحفاظ على التنسيق والترتيب الأصلي
        3. تحديد التواريخ والأرقام بدقة
        4. ملاحظة أي نص غير واضح
        
        قدم النتيجة في تنسيق JSON مع الحقول التالية:
        {
            "extracted_text": "النص المستخرج كاملاً مع الحفاظ على التنسيق",
            "confidence": "high/medium/low",
            "unclear_sections": ["قائمة بأي أجزاء غير واضحة"]
        }
        """
        
        try:
            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": image_base64
                            }
                        }
                    ]
                }],
                "generationConfig": {
                    "temperature": 0.1,
                    "topK": 32,
                    "topP": 1,
                    "maxOutputTokens": 4096,
                }
            }
            
            headers = {"Content-Type": "application/json"}
            
            response = requests.post(
                f"{self.base_url}?key={self.api_key}",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                text_content = result['candidates'][0]['content']['parts'][0]['text']
                return self.parse_gemini_response(text_content)
            else:
                raise Exception(f"Gemini API Error: {response.status_code}")
                
        except Exception as e:
            return {
                'extracted_text': f'خطأ في استخراج النص: {str(e)}',
                'confidence': 'low',
                'unclear_sections': ['API Error']
            }
    
    def parse_gemini_response(self, response_text):
        """Parse Gemini's JSON response"""
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {
                    "extracted_text": response_text,
                    "confidence": "medium",
                    "unclear_sections": []
                }
        except json.JSONDecodeError:
            return {
                "extracted_text": response_text,
                "confidence": "low",
                "unclear_sections": ["JSON parsing failed"]
            }

class RegistryDataExtractor:
    def __init__(self):
        self.arabic_months = {
            'يناير': '01', 'فبراير': '02', 'مارس': '03', 'أبريل': '04',
            'مايو': '05', 'يونيو': '06', 'يوليو': '07', 'أغسطس': '08',
            'سبتمبر': '09', 'أكتوبر': '10', 'نوفمبر': '11', 'ديسمبر': '12'
        }
        
        self.modification_keywords = [
            'دخول', 'خروج', 'حذف', 'استقالة', 'تعديل', 'تفويض',
            'إضافة', 'تغيير', 'إلغاء', 'تجديد'
        ]
    
    def extract_all_data(self, text_pages):
        """Extract all required data from all pages"""
        combined_text = '\n'.join(text_pages)
        
        return {
            "registryNumber": self.extract_registry_number(combined_text),
            "companyName": self.extract_company_name(combined_text),
            "authorizedSignatories": self.extract_authorized_signatories(combined_text),
            "nationalIds": self.extract_national_ids(combined_text),
            "expiryDate": self.extract_expiry_date(combined_text),
            "issueDate": self.extract_issue_date(combined_text),
            "businessActivity": self.extract_business_activity(combined_text),
            "currentPartners": self.extract_current_partners(combined_text),
            "contractors": self.extract_contractors(combined_text),
            "signatureAuthority": self.extract_signature_authority(combined_text),
            "modificationHistory": self.extract_modification_history(combined_text)
        }
    
    def extract_registry_number(self, text):
        """Extract commercial registry number"""
        patterns = [
            r'رقم السجل التجاري[:\s]*(\d+)',
            r'السجل التجاري رقم[:\s]*(\d+)',
            r'رقم[:\s]*(\d+)[:\s]*بالسجل التجاري',
            r'Commercial Registry No[.:\s]*(\d+)',
            r'رقم القيد[:\s]*(\d+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def extract_company_name(self, text):
        """Extract company name"""
        patterns = [
            r'اسم الشركة[:\s]*([^\n]+)',
            r'شركة[:\s]*([^\n]+?)(?:\s*-|\s*\n)',
            r'Company Name[:\s]*([^\n]+)',
            r'الاسم التجاري[:\s]*([^\n]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    def extract_authorized_signatories(self, text):
        """Extract authorized signatories"""
        signatories = []
        patterns = [
            r'المخول بالتوقيع[:\s]*([^\n]+)',
            r'المخولين بالتوقيع[:\s]*([^\n]+)',
            r'صاحب حق التوقيع[:\s]*([^\n]+)',
            r'المفوض بالتوقيع[:\s]*([^\n]+)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            signatories.extend([match.strip() for match in matches])
        
        return list(set(signatories))
    
    def extract_national_ids(self, text):
        """Extract national ID numbers (14 digits)"""
        pattern = r'\b\d{14}\b'
        ids = re.findall(pattern, text)
        return list(set(ids))
    
    def extract_expiry_date(self, text):
        """Extract expiry date"""
        keywords = ['تاريخ الانتهاء', 'ينتهي في', 'صالح حتى', 'Expires', 'انتهاء الصلاحية']
        return self.extract_dates(text, keywords)
    
    def extract_issue_date(self, text):
        """Extract issue date"""
        keywords = ['تاريخ الإصدار', 'صدر في', 'Issue Date', 'Issued', 'تاريخ التسجيل']
        return self.extract_dates(text, keywords)
    
    def extract_dates(self, text, keywords):
        """Extract dates with various Arabic and English formats"""
        for keyword in keywords:
            pattern = f'{keyword}[:\s]*([^\n]+)'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                parsed_date = self.parse_arabic_date(date_str)
                if parsed_date:
                    return parsed_date
        return None
    
    def parse_arabic_date(self, date_str):
        """Parse Arabic date formats to ISO format"""
        # Handle numeric dates
        numeric_pattern = r'(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})'
        match = re.search(numeric_pattern, date_str)
        if match:
            day, month, year = match.groups()
            return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
        
        # Handle written Arabic dates
        for arabic_month, month_num in self.arabic_months.items():
            if arabic_month in date_str:
                day_match = re.search(r'(\d{1,2})', date_str)
                year_match = re.search(r'(\d{4})', date_str)
                if day_match and year_match:
                    day = day_match.group(1)
                    year = year_match.group(1)
                    return f"{year}-{month_num}-{day.zfill(2)}"
        
        return None
    
    def extract_business_activity(self, text):
        """Extract business activity description"""
        patterns = [
            r'النشاط[:\s]*([^\n]+)',
            r'نوع النشاط[:\s]*([^\n]+)',
            r'غرض الشركة[:\s]*([^\n]+)',
            r'Business Activity[:\s]*([^\n]+)',
            r'الغرض[:\s]*([^\n]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    def extract_current_partners(self, text):
        """Extract current partners and their roles"""
        partners = []
        # This would need more sophisticated parsing based on actual document structure
        return partners
    
    def extract_contractors(self, text):
        """Extract contractors information"""
        contractors = []
        patterns = [
            r'المتعهد[:\s]*([^\n]+)',
            r'المقاول[:\s]*([^\n]+)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            contractors.extend([match.strip() for match in matches])
        
        return list(set(contractors))
    
    def extract_signature_authority(self, text):
        """Extract signature authority holders and their limits"""
        authorities = []
        # This would need more sophisticated parsing
        return authorities
    
    def extract_modification_history(self, text):
        """Extract detailed modification history"""
        modifications = []
        
        for keyword in self.modification_keywords:
            pattern = f'{keyword}[:\s]*([^\n]+)'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                modification_text = match.group(1)
                
                # Extract person name
                name_match = re.search(r'([أ-ي\s]+)', modification_text)
                person_name = name_match.group(1).strip() if name_match else None
                
                # Extract national ID
                id_match = re.search(r'\b(\d{14})\b', modification_text)
                national_id = id_match.group(1) if id_match else None
                
                # Extract date
                date_match = re.search(r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{4})', modification_text)
                date = self.parse_arabic_date(date_match.group(1)) if date_match else None
                
                modifications.append({
                    "type": keyword,
                    "personName": person_name,
                    "date": date,
                    "nationalId": national_id,
                    "fullText": modification_text
                })
        
        return modifications

# Initialize processors
pdf_processor = PDFProcessor()
ocr_engine = GeminiOCR(app.config['GEMINI_API_KEY'])
data_extractor = RegistryDataExtractor()

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>محلل وثائق السجل التجاري المصري</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Cairo', sans-serif;
            direction: rtl;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            color: #333;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        }
        .header {
            text-align: center;
            margin-bottom: 40px;
            color: #667eea;
        }
        .title {
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        .subtitle {
            font-size: 1.2rem;
            opacity: 0.8;
            font-weight: 300;
        }
        .upload-section {
            background: linear-gradient(135deg, #f8f9ff 0%, #e3f2fd 100%);
            border-radius: 15px;
            padding: 40px;
            margin-bottom: 30px;
            border: 3px dashed #667eea;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        .upload-section:hover {
            border-color: #764ba2;
            background: linear-gradient(135deg, #f0f4ff 0%, #e8f5e8 100%);
            transform: translateY(-2px);
        }
        .upload-icon {
            font-size: 4rem;
            color: #667eea;
            margin-bottom: 20px;
        }
        .upload-text {
            font-size: 1.3rem;
            margin-bottom: 10px;
            font-weight: 600;
        }
        .upload-subtext {
            color: #666;
            margin-bottom: 20px;
        }
        .upload-btn {
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            border: none;
            padding: 15px 40px;
            border-radius: 30px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        .upload-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
        }
        .progress-section {
            display: none;
            background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
            padding: 30px;
            border-radius: 15px;
            margin-bottom: 30px;
            text-align: center;
        }
        .progress-title {
            font-size: 1.5rem;
            margin-bottom: 20px;
            color: #667eea;
            font-weight: 600;
        }
        .progress-bar {
            width: 100%;
            height: 12px;
            background: #ddd;
            border-radius: 6px;
            overflow: hidden;
            margin: 20px 0;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(45deg, #4caf50, #8bc34a);
            width: 0%;
            transition: width 0.5s ease;
            border-radius: 6px;
        }
        .progress-text {
            color: #666;
            font-size: 1.1rem;
            margin-top: 10px;
        }
        .results-section {
            display: none;
            background: #f8f9fa;
            padding: 30px;
            border-radius: 15px;
            margin-bottom: 20px;
        }
        .results-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 30px;
            padding-bottom: 20px;
            border-bottom: 2px solid #e9ecef;
        }
        .results-title {
            font-size: 1.8rem;
            color: #28a745;
            font-weight: 700;
        }
        .tabs {
            display: flex;
            border-bottom: 2px solid #e9ecef;
            margin-bottom: 30px;
            overflow-x: auto;
        }
        .tab-btn {
            background: none;
            border: none;
            padding: 15px 25px;
            cursor: pointer;
            font-weight: 600;
            color: #666;
            border-bottom: 3px solid transparent;
            transition: all 0.3s ease;
            white-space: nowrap;
            font-size: 1rem;
        }
        .tab-btn.active {
            color: #667eea;
            border-bottom-color: #667eea;
            background: rgba(102, 126, 234, 0.1);
        }
        .tab-content {
            display: none;
        }
        .tab-content.active {
            display: block;
        }
        .data-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .data-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            border-right: 4px solid #667eea;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            transition: transform 0.2s ease;
        }
        .data-card:hover {
            transform: translateY(-2px);
        }
        .data-card.full-width {
            grid-column: 1 / -1;
        }
        .data-card h4 {
            color: #333;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 1.1rem;
        }
        .data-card p {
            color: #666;
            font-size: 1.1rem;
            line-height: 1.5;
        }
        .data-card ul {
            list-style: none;
        }
        .data-card li {
            background: #f8f9fa;
            padding: 8px 12px;
            margin: 5px 0;
            border-radius: 5px;
            border-right: 3px solid #28a745;
        }
        .action-buttons {
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
        }
        .action-btn {
            padding: 12px 25px;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
            font-size: 1rem;
        }
        .download-btn { 
            background: #28a745; 
            color: white; 
            box-shadow: 0 4px 15px rgba(40, 167, 69, 0.4);
        }
        .print-btn { 
            background: #6c757d; 
            color: white; 
            box-shadow: 0 4px 15px rgba(108, 117, 125, 0.4);
        }
        .share-btn { 
            background: #17a2b8; 
            color: white; 
            box-shadow: 0 4px 15px rgba(23, 162, 184, 0.4);
        }
        .action-btn:hover {
            transform: translateY(-2px);
        }
        .error-section {
            display: none;
            background: linear-gradient(135deg, #ffebee 0%, #fce4ec 100%);
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            color: #c62828;
            border: 2px solid #ffcdd2;
        }
        .error-icon {
            font-size: 4rem;
            margin-bottom: 20px;
        }
        .error-title {
            font-size: 1.5rem;
            margin-bottom: 15px;
            font-weight: 600;
        }
        .retry-btn {
            background: #dc3545;
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 25px;
            cursor: pointer;
            font-weight: 600;
            margin-top: 20px;
            transition: all 0.3s ease;
        }
        .retry-btn:hover {
            background: #c82333;
            transform: translateY(-2px);
        }
        .metadata-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }
        .metadata-card {
            background: white;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid #e9ecef;
        }
        .metadata-card h4 {
            color: #667eea;
            margin-bottom: 8px;
            font-size: 0.9rem;
        }
        .metadata-card p {
            font-size: 1.2rem;
            font-weight: 600;
            color: #333;
        }
        @media (max-width: 768px) {
            .container { padding: 20px; }
            .title { font-size: 2rem; }
            .data-grid { grid-template-columns: 1fr; }
            .results-header { flex-direction: column; gap: 20px; }
            .tabs { flex-direction: column; }
            .tab-btn { text-align: center; }
            .action-buttons { justify-content: center; }
        }
        .fade-in {
            animation: fadeIn 0.5s ease-in;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1 class="title">
                <i class="fas fa-file-contract"></i>
                محلل وثائق السجل التجاري المصري
            </h1>
            <p class="subtitle">Egyptian Commercial Registry Document Analyzer</p>
        </div>

        <div class="upload-section" onclick="document.getElementById('fileInput').click()">
            <div class="upload-icon">
                <i class="fas fa-cloud-upload-alt"></i>
            </div>
            <h3 class="upload-text">رفع ملف PDF</h3>
            <p class="upload-subtext">اسحب الملف هنا أو اضغط للاختيار</p>
            <input type="file" id="fileInput" accept=".pdf" style="display: none;">
            <button class="upload-btn">
                <i class="fas fa-folder-open"></i>
                اختيار ملف PDF
            </button>
        </div>

        <div class="progress-section" id="progressSection">
            <h3 class="progress-title">
                <i class="fas fa-cogs"></i>
                جاري المعالجة...
            </h3>
            <div class="progress-bar">
                <div class="progress-fill" id="progressFill"></div>
            </div>
            <p class="progress-text" id="progressText">جاري تحليل الوثيقة...</p>
        </div>

        <div class="results-section" id="resultsSection">
            <div class="results-header">
                <h2 class="results-title">
                    <i class="fas fa-check-circle"></i>
                    نتائج التحليل
                </h2>
                <div class="action-buttons">
                    <button class="action-btn download-btn" id="downloadBtn">
                        <i class="fas fa-download"></i>
                        تحميل JSON
                    </button>
                    <button class="action-btn print-btn" id="printBtn">
                        <i class="fas fa-print"></i>
                        طباعة
                    </button>
                    <button class="action-btn share-btn" id="shareBtn">
                        <i class="fas fa-share"></i>
                        مشاركة
                    </button>
                </div>
            </div>

            <div class="tabs">
                <button class="tab-btn active" data-tab="extracted">
                    <i class="fas fa-database"></i>
                    البيانات المستخرجة
                </button>
                <button class="tab-btn" data-tab="corrections">
                    <i class="fas fa-edit"></i>
                    اقتراحات التصحيح
                </button>
                <button class="tab-btn" data-tab="metadata">
                    <i class="fas fa-info-circle"></i>
                    معلومات المعالجة
                </button>
            </div>

            <div class="tab-content active" id="extractedTab">
                <div class="data-grid" id="dataGrid">
                    <!-- Data will be populated here -->
                </div>
            </div>

            <div class="tab-content" id="correctionsTab">
                <div id="correctionsList">
                    <!-- Corrections will be populated here -->
                </div>
            </div>

            <div class="tab-content" id="metadataTab">
                <div class="metadata-grid" id="metadataGrid">
                    <!-- Metadata will be populated here -->
                </div>
            </div>
        </div>

        <div class="error-section" id="errorSection">
            <div class="error-icon">
                <i class="fas fa-exclamation-triangle"></i>
            </div>
            <h3 class="error-title">حدث خطأ أثناء المعالجة</h3>
            <p id="errorMessage"></p>
            <button class="retry-btn" onclick="location.reload()">
                <i class="fas fa-redo"></i>
                إعادة المحاولة
            </button>
        </div>
    </div>

    <script>
        let currentResults = null;

        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                processFile(file);
            }
        });

        // Drag and drop functionality
        const uploadSection = document.querySelector('.upload-section');
        
        uploadSection.addEventListener('dragover', function(e) {
            e.preventDefault();
            this.style.borderColor = '#28a745';
            this.style.background = 'linear-gradient(135deg, #f0fff4 0%, #e8f5e8 100%)';
        });

        uploadSection.addEventListener('dragleave', function(e) {
            this.style.borderColor = '#667eea';
            this.style.background = 'linear-gradient(135deg, #f8f9ff 0%, #e3f2fd 100%)';
        });

        uploadSection.addEventListener('drop', function(e) {
            e.preventDefault();
            this.style.borderColor = '#667eea';
            this.style.background = 'linear-gradient(135deg, #f8f9ff 0%, #e3f2fd 100%)';
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                const file = files[0];
                if (file.type === 'application/pdf') {
                    document.getElementById('fileInput').files = files;
                    processFile(file);
                } else {
                    showError('يرجى اختيار ملف PDF صالح');
                }
            }
        });

        function processFile(file) {
            showProgress();
            
            const formData = new FormData();
            formData.append('file', file);

            fetch('/process', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showResults(data.results);
                    currentResults = data.results;
                } else {
                    showError(data.error);
                }
            })
            .catch(error => {
                showError('فشل في الاتصال بالخادم');
            });
        }

        function showProgress() {
            document.getElementById('progressSection').style.display = 'block';
            document.getElementById('resultsSection').style.display = 'none';
            document.getElementById('errorSection').style.display = 'none';
            
            let progress = 0;
            const progressSteps = [
                'جاري رفع الملف...',
                'تحويل PDF إلى صور...',
                'استخراج النص بتقنية OCR...',
                'تحليل البيانات...',
                'إنشاء النتائج...'
            ];
            let stepIndex = 0;
            
            const interval = setInterval(() => {
                progress += Math.random() * 15;
                if (progress > 90) progress = 90;
                
                document.getElementById('progressFill').style.width = progress + '%';
                
                if (stepIndex < progressSteps.length - 1 && progress > (stepIndex + 1) * 18) {
                    stepIndex++;
                    document.getElementById('progressText').textContent = progressSteps[stepIndex];
                }
            }, 800);
            
            setTimeout(() => {
                clearInterval(interval);
                document.getElementById('progressFill').style.width = '100%';
                document.getElementById('progressText').textContent = 'اكتملت المعالجة!';
            }, 5000);
        }

        function showResults(results) {
            document.getElementById('progressSection').style.display = 'none';
            document.getElementById('resultsSection').style.display = 'block';
            document.getElementById('resultsSection').classList.add('fade-in');
            
            populateExtractedData(results.extractedData);
            populateCorrections(results.correctionSuggestions || []);
            populateMetadata(results.processingMetadata);
        }

        function populateExtractedData(data) {
            const dataGrid = document.getElementById('dataGrid');
            dataGrid.innerHTML = '';
            
            const fields = [
                { key: 'registryNumber', label: 'رقم السجل التجاري', icon: 'fas fa-hashtag' },
                { key: 'companyName', label: 'اسم الشركة', icon: 'fas fa-building' },
                { key: 'businessActivity', label: 'النشاط التجاري', icon: 'fas fa-briefcase', fullWidth: true },
                { key: 'issueDate', label: 'تاريخ الإصدار', icon: 'fas fa-calendar-plus' },
                { key: 'expiryDate', label: 'تاريخ الانتهاء', icon: 'fas fa-calendar-times' }
            ];
            
            fields.forEach(field => {
                const card = document.createElement('div');
                card.className = `data-card ${field.fullWidth ? 'full-width' : ''}`;
                
                const value = data[field.key] || 'غير متوفر';
                
                card.innerHTML = `
                    <h4><i class="${field.icon}"></i> ${field.label}</h4>
                    <p>${value}</p>
                `;
                
                dataGrid.appendChild(card);
            });
            
            // Handle arrays
            if (data.authorizedSignatories && data.authorizedSignatories.length > 0) {
                const card = document.createElement('div');
                card.className = 'data-card';
                card.innerHTML = `
                    <h4><i class="fas fa-pen-fancy"></i> المخولين بالتوقيع</h4>
                    <ul>
                        ${data.authorizedSignatories.map(sig => `<li>${sig}</li>`).join('')}
                    </ul>
                `;
                dataGrid.appendChild(card);
            }
            
            if (data.nationalIds && data.nationalIds.length > 0) {
                const card = document.createElement('div');
                card.className = 'data-card';
                card.innerHTML = `
                    <h4><i class="fas fa-id-card"></i> أرقام الهوية الوطنية</h4>
                    <ul>
                        ${data.nationalIds.map(id => `<li>${id}</li>`).join('')}
                    </ul>
                `;
                dataGrid.appendChild(card);
            }
        }

        function populateCorrections(corrections) {
            const correctionsList = document.getElementById('correctionsList');
            
            if (corrections.length === 0) {
                correctionsList.innerHTML = `
                    <div style="text-align: center; padding: 40px; color: #28a745;">
                        <i class="fas fa-check-circle" style="font-size: 3rem; margin-bottom: 20px;"></i>
                        <h3>ممتاز! لا توجد اقتراحات تصحيح</h3>
                        <p>جودة استخراج البيانات عالية</p>
                    </div>
                `;
            } else {
                correctionsList.innerHTML = corrections.map(correction => `
                    <div style="background: #fff3cd; border: 1px solid #ffeaa7; border-radius: 8px; padding: 15px; margin-bottom: 15px;">
                        <h5 style="color: #856404; margin-bottom: 8px;">حقل: ${correction.field}</h5>
                        <div style="background: #f8d7da; padding: 8px; border-radius: 4px; margin: 5px 0;">
                            <strong>النص الأصلي:</strong> ${correction.originalText}
                        </div>
                        <div style="background: #d1edff; padding: 8px; border-radius: 4px; margin: 5px 0;">
                            <strong>الاقتراح:</strong> ${correction.suggestedCorrection}
                        </div>
                        <small>مستوى الثقة: ${correction.confidence}</small>
                    </div>
                `).join('');
            }
        }

        function populateMetadata(metadata) {
            const metadataGrid = document.getElementById('metadataGrid');
            
            const metadataFields = [
                { key: 'totalPages', label: 'عدد الصفحات' },
                { key: 'processingTime', label: 'وقت المعالجة' },
                { key: 'ocrConfidence', label: 'مستوى الثقة في OCR' },
                { key: 'fileSize', label: 'حجم الملف' }
            ];
            
            metadataGrid.innerHTML = metadataFields.map(field => `
                <div class="metadata-card">
                    <h4>${field.label}</h4>
                    <p>${metadata[field.key] || 'غير متوفر'}</p>
                </div>
            `).join('');
        }

        function showError(message) {
            document.getElementById('progressSection').style.display = 'none';
            document.getElementById('resultsSection').style.display = 'none';
            document.getElementById('errorSection').style.display = 'block';
            document.getElementById('errorMessage').textContent = message;
        }

        // Tab switching
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', function() {
                const tabName = this.dataset.tab;
                
                // Remove active class from all tabs and contents
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                
                // Add active class to selected tab and content
                this.classList.add('active');
                document.getElementById(tabName + 'Tab').classList.add('active');
            });
        });

        // Action buttons
        document.getElementById('downloadBtn').addEventListener('click', function() {
            if (currentResults) {
                const dataStr = JSON.stringify(currentResults, null, 2);
                const dataBlob = new Blob([dataStr], {type: 'application/json'});
                const url = URL.createObjectURL(dataBlob);
                const link = document.createElement('a');
                link.href = url;
                link.download = `registry_analysis_${Date.now()}.json`;
                link.click();
                URL.revokeObjectURL(url);
            }
        });

        document.getElementById('printBtn').addEventListener('click', function() {
            window.print();
        });

        document.getElementById('shareBtn').addEventListener('click', function() {
            if (navigator.share && currentResults) {
                navigator.share({
                    title: 'نتائج تحليل السجل التجاري',
                    text: `تم تحليل وثيقة السجل التجاري للشركة: ${currentResults.extractedData.companyName || 'غير محدد'}`,
                    url: window.location.href
                });
            } else {
                const text = `نتائج تحليل السجل التجاري\\nالشركة: ${currentResults.extractedData.companyName || 'غير محدد'}\\nرقم السجل: ${currentResults.extractedData.registryNumber || 'غير محدد'}`;
                navigator.clipboard.writeText(text).then(() => {
                    alert('تم نسخ النتائج إلى الحافظة');
                });
            }
        });
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/process', methods=['POST'])
def process_document():
    start_time = time.time()
    
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'لم يتم اختيار ملف'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'لم يتم اختيار ملف'})
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({'success': False, 'error': 'يرجى اختيار ملف PDF صالح'})
        
        # Read file content
        file_content = file.read()
        file_size = len(file_content)
        
        if file_size > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'success': False, 'error': 'حجم الملف كبير جداً (الحد الأقصى 50 ميجابايت)'})
        
        # Step 1: Convert PDF to images
        try:
            images = pdf_processor.convert_pdf_to_images(file_content)
            total_pages = len(images)
        except Exception as e:
            return jsonify({'success': False, 'error': f'فشل في معالجة ملف PDF: {str(e)}'})
        
        # Step 2: Extract text from each image using OCR
        extracted_texts = []
        ocr_confidences = []
        
        for i, image in enumerate(images):
            try:
                image_base64 = pdf_processor.image_to_base64(image)
                ocr_result = ocr_engine.extract_text_from_image(image_base64)
                extracted_texts.append(ocr_result['extracted_text'])
                
                # Convert confidence to numeric
                confidence_map = {'high': 0.9, 'medium': 0.7, 'low': 0.5}
                ocr_confidences.append(confidence_map.get(ocr_result['confidence'], 0.7))
                
            except Exception as e:
                extracted_texts.append(f'خطأ في معالجة الصفحة {i+1}: {str(e)}')
                ocr_confidences.append(0.3)
        
        # Step 3: Extract structured data
        try:
            extracted_data = data_extractor.extract_all_data(extracted_texts)
        except Exception as e:
            extracted_data = {
                'error': f'خطأ في استخراج البيانات: {str(e)}',
                'raw_text': extracted_texts
            }
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Generate correction suggestions (simplified)
        correction_suggestions = []
        avg_confidence = sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else 0.5
        
        if avg_confidence < 0.8:
            correction_suggestions.append({
                'field': 'general',
                'originalText': 'جودة OCR منخفضة',
                'suggestedCorrection': 'يُنصح بمراجعة النتائج يدوياً',
                'confidence': 'low'
            })
        
        # Prepare final results
        results = {
            'extractedData': extracted_data,
            'correctionSuggestions': correction_suggestions,
            'processingMetadata': {
                'totalPages': total_pages,
                'processingTime': f"{processing_time:.1f} ثانية",
                'ocrConfidence': f"{avg_confidence * 100:.1f}%",
                'fileSize': f"{file_size / (1024*1024):.2f} MB",
                'timestamp': datetime.now().isoformat()
            },
            'rawTexts': extracted_texts if app.config.get('DEBUG') else None
        }
        
        return jsonify({'success': True, 'results': results})
        
    except Exception as e:
        return jsonify({'success': False, 'error': f'خطأ في الخادم: {str(e)}'})

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'message': 'محلل وثائق السجل التجاري يعمل بنجاح! 🌐',
        'version': '1.0.0',
        'gemini_api_configured': bool(app.config['GEMINI_API_KEY']),
        'timestamp': datetime.now().isoformat()
    })

@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'حجم الملف كبير جداً'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'success': False, 'error': 'الصفحة غير موجودة'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'success': False, 'error': 'خطأ في الخادم'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    print("🚀 بدء تشغيل محلل وثائق السجل التجاري المصري...")
    print(f"📱 الرابط: http://localhost:{port}")
    print(f"🔑 Gemini API: {'مُفعَّل' if app.config['GEMINI_API_KEY'] else 'غير مُفعَّل'}")
    print("⚠️  للإيقاف: اضغط Ctrl+C")
    
    app.run(host='0.0.0.0', port=port, debug=debug)